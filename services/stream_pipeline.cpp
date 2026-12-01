/**
 * @file stream_pipeline.cpp
 * @brief StreamPipeline 建图 / 健康钩子；StreamRegistry 多路登记与粘性 channel。
 */

#include "stream_pipeline.h"

#include <cstdlib>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "../objects/vp_frame_meta.h"
#include "../utils/logger/vp_logger.h"
#ifdef VP_WITH_MQTT
#include "../telemetry/mqtt_module.h"
#endif

namespace vp_services {
namespace {

int64_t steady_now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               clock::now().time_since_epoch())
        .count();
}

}  // namespace

// ---------------------------------------------------------------------------
// StreamPipeline
// ---------------------------------------------------------------------------

StreamPipeline::StreamPipeline(Options options) : options_(std::move(options)) {
    if (options_.input_url.empty() || options_.output_url.empty()) {
        throw std::runtime_error("input_url / output_url 不能为空");
    }
}

StreamPipeline::~StreamPipeline() {
    stop();
}

void StreamPipeline::apply_model_info(const ModelInfo& info) {
    options_.model_path = info.onnx_path;
    options_.model_id = info.id;
    options_.class_names = info.class_names;
}

void StreamPipeline::sync_event_sink_config() {
    if (!event_sink_) return;
    auto cfg = event_sink_->config();
    cfg.task_id = options_.task_id;
    cfg.output_url = options_.output_url;
    cfg.device_sn = options_.device_sn;
    if (!options_.image_url_prefix.empty()) {
        cfg.image_url_prefix = options_.image_url_prefix;
    } else if (const char* p = std::getenv("VP_EVENT_URL_PREFIX")) {
        cfg.image_url_prefix = p;
    }
    cfg.track_enabled = track_ && track_->enabled();
#ifdef VP_WITH_MQTT
    cfg.geo_enabled = geo_ && geo_->enabled();
#else
    cfg.geo_enabled = false;
#endif
    cfg.enabled = true;
    event_sink_->configure(cfg);
}

// 从 track 往后重新挂线（geo 可选）。调用前须持 graph_mutex_。
void StreamPipeline::rewire_locked() {
#ifdef VP_WITH_MQTT
    if (geo_) geo_->detach();
#endif
    if (draw_) draw_->detach();
    if (event_sink_) event_sink_->detach();
    if (des_) des_->detach();

    std::shared_ptr<vp_nodes::vp_node> tail = track_;
#ifdef VP_WITH_MQTT
    if (geo_) {
        geo_->attach_to({tail});
        tail = geo_;
    }
#endif
    draw_->attach_to({tail});
    event_sink_->attach_to({draw_});
    des_->attach_to({event_sink_});
    sync_event_sink_config();
}

// des 出帧 → 刷新 fps/latency；src 流信息 → 开流初期避免一直 waiting
// draw 出帧 → 节流编码 JPEG 供控制台 /preview /mjpeg
void StreamPipeline::install_hooks_locked() {
    if (des_) {
        des_->set_stream_status_hooker(
            [this](std::string, vp_nodes::vp_stream_status st) {
                last_push_ms_.store(steady_now_ms());
                out_fps_.store(st.fps);
                latency_ms_.store(st.latency);
                last_frame_index_.store(st.frame_index);
            });
    }
    if (src_) {
        src_->set_stream_info_hooker(
            [this](std::string, vp_nodes::vp_stream_info) {
                // 拉到流信息也算活跃（推送钩子未触发前）
                if (last_push_ms_.load() == 0) {
                    last_push_ms_.store(steady_now_ms());
                }
            });
    }
    if (draw_) {
        draw_->set_meta_leaving_hooker(
            [this](std::string, int, std::shared_ptr<vp_objects::vp_meta> meta) {
                auto fm = std::dynamic_pointer_cast<vp_objects::vp_frame_meta>(meta);
                if (!fm) return;
                const int64_t now = steady_now_ms();
                // ~6–7 fps 预览，避免每帧 JPEG 拖垮推流线程
                if (now - last_preview_ms_.load() < 150) return;
                const cv::Mat& src_img =
                    !fm->osd_frame.empty() ? fm->osd_frame : fm->frame;
                if (src_img.empty()) return;

                cv::Mat small;
                constexpr int kMaxW = 480;
                if (src_img.cols > kMaxW) {
                    const double scale = static_cast<double>(kMaxW) / src_img.cols;
                    cv::resize(src_img, small, cv::Size(), scale, scale, cv::INTER_AREA);
                } else {
                    small = src_img;
                }
                std::vector<uchar> buf;
                static const std::vector<int> kJpegParams = {
                    cv::IMWRITE_JPEG_QUALITY, 70};
                if (!cv::imencode(".jpg", small, buf, kJpegParams) || buf.empty()) {
                    return;
                }
                {
                    std::lock_guard<std::mutex> lock(preview_mutex_);
                    preview_jpeg_.assign(buf.begin(), buf.end());
                }
                last_preview_ms_.store(now);
            });
    }
}

void StreamPipeline::teardown_nodes() {
    // 先摘钩子，避免拆节点过程中回调进已半销毁的 StreamPipeline
    if (draw_) {
        draw_->set_meta_leaving_hooker(nullptr);
    }
    if (des_) {
        des_->set_stream_status_hooker(nullptr);
    }
    if (src_) {
        src_->set_stream_info_hooker(nullptr);
        src_->stop();  // 关 gate，停止继续出帧
        src_->detach_recursively();
        src_.reset();  // join 拉流线程
    }
    // 下游按拓扑顺序析构：各自 deinitialized() 会 join 工作线程
    infer_.reset();
    track_.reset();
#ifdef VP_WITH_MQTT
    geo_.reset();
#endif
    draw_.reset();
    event_sink_.reset();
    des_.reset();
    {
        std::lock_guard<std::mutex> lock(preview_mutex_);
        preview_jpeg_.clear();
    }
    last_preview_ms_.store(0);
}

void StreamPipeline::switch_model(const std::string& model_key_or_path) {
    if (phase_.load() != PipePhase::Running) {
        throw std::runtime_error("流未就绪，无法切模型");
    }
    auto info = ModelCatalog::instance().resolve(model_key_or_path);
    std::lock_guard<std::mutex> lock(graph_mutex_);
    if (!infer_) throw std::runtime_error("推理节点未就绪");
    infer_->reload_model(info.onnx_path, info.class_names);
    apply_model_info(info);
    if (track_) track_->reset();
    VP_INFO("[stream] switch model task=" + options_.task_id +
            " model=" + info.id + " path=" + info.onnx_path +
            " classes=" + std::to_string(info.class_names.size()));
}

// 不阻塞调用方：加载 ORT / 建 GStreamer 图可能较慢
void StreamPipeline::start_async() {
    if (phase_.load() == PipePhase::Starting || phase_.load() == PipePhase::Running) {
        return;
    }
    stop_done_.store(false);
    phase_.store(PipePhase::Starting);
    {
        std::lock_guard<std::mutex> lock(err_mutex_);
        last_error_.clear();
    }
    if (start_thread_.joinable()) start_thread_.join();
    start_thread_ = std::thread([this]() {
        try {
            start_sync();
        } catch (const std::exception& e) {
            {
                std::lock_guard<std::mutex> lock(err_mutex_);
                last_error_ = e.what();
            }
            phase_.store(PipePhase::Error);
            running_.store(false);
            VP_ERROR(std::string("[stream] start failed task=") + options_.task_id +
                     " err=" + e.what());
            try {
                std::lock_guard<std::mutex> lock(graph_mutex_);
                teardown_nodes();
            } catch (...) {
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(err_mutex_);
                last_error_ = "unknown start error";
            }
            phase_.store(PipePhase::Error);
            running_.store(false);
            try {
                std::lock_guard<std::mutex> lock(graph_mutex_);
                teardown_nodes();
            } catch (...) {
            }
        }
    });
}

void StreamPipeline::start_sync() {
    if (running_.exchange(true)) return;

    // 解析模型：优先 model_id，否则 model_path；失败仅告警，后续仍用路径建节点
    try {
        const std::string key = !options_.model_id.empty()
            ? options_.model_id
            : options_.model_path;
        if (!key.empty()) {
            auto info = ModelCatalog::instance().resolve(key);
            apply_model_info(info);
            if (options_.class_names.empty()) {
                options_.class_names = info.class_names;
            }
        }
    } catch (const std::exception& e) {
        VP_WARN(std::string("[stream] 模型解析: ") + e.what());
    }

    const bool rtsp = options_.input_url.rfind("rtsp://", 0) == 0;
    const std::string decoder = options_.decoder.empty() ? "avdec_h264" : options_.decoder;
    const std::string encoder = options_.encoder.empty()
        ? "x264enc tune=zerolatency speed-preset=ultrafast"
        : options_.encoder;

    if (options_.channel < 0) options_.channel = 0;

    try {
        if (rtsp) {
            src_ = std::make_shared<vp_nodes::vp_rtsp_src_node>(
                "rtsp_src_" + std::to_string(options_.channel),
                options_.channel, options_.input_url, 1.0f, decoder);
        } else {
            src_ = std::make_shared<vp_nodes::vp_rtmp_src_node>(
                "rtmp_src_" + std::to_string(options_.channel),
                options_.channel, options_.input_url, 1.0f, decoder);
        }

        infer_ = std::make_shared<vp_nodes::vp_yolo11_ort_node>(
            "yolo_" + std::to_string(options_.channel),
            options_.model_path, options_.class_names,
            options_.gpu_id, options_.conf, options_.nms);
        track_ = std::make_shared<vp_nodes::vp_centroid_track_node>(
            "track_" + std::to_string(options_.channel));
#ifdef VP_WITH_MQTT
        geo_ = std::make_shared<vp_nodes::vp_geo_node>(
            "geo_" + std::to_string(options_.channel),
            options_.output_url,
            options_.device_sn,
            mqtt_module::getMQTTService());
        geo_->set_enabled(false);
#endif
        draw_ = std::make_shared<vp_nodes::vp_box_draw_node>(
            "draw_" + std::to_string(options_.channel));

        vp_nodes::vp_event_sink_node::Config ecfg;
        ecfg.task_id = options_.task_id;
        ecfg.output_url = options_.output_url;
        ecfg.device_sn = options_.device_sn;
        if (!options_.image_url_prefix.empty()) ecfg.image_url_prefix = options_.image_url_prefix;
        else if (const char* p = std::getenv("VP_EVENT_URL_PREFIX")) ecfg.image_url_prefix = p;
        event_sink_ = std::make_shared<vp_nodes::vp_event_sink_node>(
            "event_" + std::to_string(options_.channel), ecfg);

        des_ = std::make_shared<vp_nodes::vp_rtmp_des_node>(
            "rtmp_des_" + std::to_string(options_.channel),
            options_.channel, options_.output_url, vp_objects::vp_size(),
            options_.bitrate, true, encoder);

        track_->set_enabled(true);

        {
            std::lock_guard<std::mutex> lock(graph_mutex_);
            infer_->attach_to({src_});
            track_->attach_to({infer_});
            rewire_locked();
            install_hooks_locked();
        }

        start_ms_.store(steady_now_ms());
        last_push_ms_.store(0);
        out_fps_.store(0.f);
        latency_ms_.store(0);
        last_frame_index_.store(-1);
        last_preview_ms_.store(0);
        {
            std::lock_guard<std::mutex> lock(preview_mutex_);
            preview_jpeg_.clear();
        }

        VP_INFO("[stream] start task=" + options_.task_id +
                " ch=" + std::to_string(options_.channel) +
                " pull=" + options_.input_url +
                " push=" + des_->to_string() +
                " model=" + options_.model_path +
                " classes=" + std::to_string(options_.class_names.size())
#ifdef VP_WITH_MQTT
                + " mqtt=on"
#else
                + " mqtt=off"
#endif
        );
        src_->start();
        phase_.store(PipePhase::Running);
    } catch (...) {
        running_.store(false);
        {
            std::lock_guard<std::mutex> lock(graph_mutex_);
            teardown_nodes();
        }
        throw;
    }
}

void StreamPipeline::stop() {
    // Registry::stop 与 ~StreamPipeline 都会进来；只拆一次
    if (stop_done_.exchange(true)) {
        return;
    }
    // 先等异步开流结束，再拆节点，避免半初始化状态
    if (start_thread_.joinable()) {
        start_thread_.join();
    }
    phase_.store(PipePhase::Stopped);
    running_.store(false);
    {
        std::lock_guard<std::mutex> lock(graph_mutex_);
        teardown_nodes();
    }
    VP_INFO("[stream] stopped task=" + options_.task_id +
            " output=" + options_.output_url);
}

bool StreamPipeline::running() const {
    return running_.load() && phase_.load() == PipePhase::Running;
}

std::string StreamPipeline::last_error() const {
    std::lock_guard<std::mutex> lock(err_mutex_);
    return last_error_;
}

int64_t StreamPipeline::last_frame_age_ms() const {
    const int64_t last = last_push_ms_.load();
    if (last <= 0) return -1;
    return steady_now_ms() - last;
}

bool StreamPipeline::copy_preview_jpeg(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lock(preview_mutex_);
    if (preview_jpeg_.empty()) return false;
    out = preview_jpeg_;
    return true;
}

std::string StreamPipeline::health() const {
    const auto ph = phase_.load();
    if (ph == PipePhase::Starting) return "starting";
    if (ph == PipePhase::Error) return "error";
    if (ph == PipePhase::Stopped || ph == PipePhase::Idle) return "stopped";
    if (ph != PipePhase::Running) return "stopped";

    const int64_t now = steady_now_ms();
    const int64_t last = last_push_ms_.load();
    if (last <= 0) {
        // 15s 仍无帧：多半拉流失败或推流未通
        const int64_t started = start_ms_.load();
        if (started > 0 && (now - started) > 15000) return "stalled";
        return "waiting";
    }
    if ((now - last) > 5000) return "stalled";  // 5s 无出帧
    return "ok";
}

std::string StreamPipeline::actual_output_url() const {
    const int ch = options_.channel;
    if (ch >= 0) return options_.output_url + "_" + std::to_string(ch);
    std::lock_guard<std::mutex> lock(graph_mutex_);
    if (des_ && !des_->rtmp_url.empty()) return des_->rtmp_url;
    return options_.output_url;
}

// ---------------------------------------------------------------------------
// StreamRegistry
// ---------------------------------------------------------------------------

StreamRegistry& StreamRegistry::instance() {
    static StreamRegistry reg;
    return reg;
}

int StreamRegistry::alloc_channel_locked(const std::string& output_url) {
    auto it = channel_by_url_.find(output_url);
    if (it != channel_by_url_.end()) return it->second;
    const int ch = next_channel_++;
    channel_by_url_[output_url] = ch;
    return ch;
}

std::shared_ptr<StreamPipeline> StreamRegistry::start(StreamPipeline::Options options, bool* created) {
    std::shared_ptr<StreamPipeline> dead;
    std::shared_ptr<StreamPipeline> pipe;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = streams_.find(options.output_url);
        if (it != streams_.end()) {
            const auto ph = it->second->phase();
            // Starting/Running：复用；Error/Stopped：摘掉后重建（channel 仍粘性）
            if (ph == PipePhase::Starting || ph == PipePhase::Running) {
                if (created) *created = false;
                return it->second;
            }
            dead = it->second;
            streams_.erase(it);
        }
        if (options.channel < 0) {
            options.channel = alloc_channel_locked(options.output_url);
        } else {
            channel_by_url_[options.output_url] = options.channel;
        }
        pipe = std::make_shared<StreamPipeline>(std::move(options));
        streams_[pipe->options().output_url] = pipe;
        if (created) *created = true;
    }
    if (dead) dead->stop();
    // 锁外异步开流，避免长时间占用 Registry 锁 / 阻塞 HTTP
    pipe->start_async();
    return pipe;
}

bool StreamRegistry::stop(const std::string& output_url) {
    std::shared_ptr<StreamPipeline> pipe;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = streams_.find(output_url);
        if (it == streams_.end()) return false;
        pipe = it->second;
        streams_.erase(it);
        // 故意不删 channel_by_url_，保证 push_url 稳定
    }
    if (pipe) pipe->stop();
    return true;
}

void StreamRegistry::stop_all() {
    std::vector<std::shared_ptr<StreamPipeline>> pipes;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pipes.reserve(streams_.size());
        for (auto& kv : streams_) pipes.push_back(kv.second);
        streams_.clear();
    }
    for (auto& p : pipes) {
        if (p) p->stop();
    }
    VP_INFO("[stream] stop_all count=" + std::to_string(pipes.size()));
}

std::shared_ptr<StreamPipeline> StreamRegistry::get(const std::string& output_url) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = streams_.find(output_url);
    return it == streams_.end() ? nullptr : it->second;
}

std::vector<std::string> StreamRegistry::list() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> out;
    out.reserve(streams_.size());
    for (const auto& kv : streams_) out.push_back(kv.first);
    return out;
}

std::vector<StreamStatus> StreamRegistry::list_status() const {
    // 先拷贝 shared_ptr，再在锁外读健康字段，缩短持锁时间
    std::vector<std::shared_ptr<StreamPipeline>> pipes;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pipes.reserve(streams_.size());
        for (const auto& kv : streams_) pipes.push_back(kv.second);
    }
    std::vector<StreamStatus> out;
    out.reserve(pipes.size());
    for (const auto& pipe : pipes) {
        if (!pipe) continue;
        StreamStatus st;
        const auto& opt = pipe->options();
        st.output_url = opt.output_url;
        st.push_url = pipe->actual_output_url();
        st.input_url = opt.input_url;
        st.task_id = opt.task_id;
        st.model_id = opt.model_id;
        st.model_path = opt.model_path;
        st.health = pipe->health();
        st.error = pipe->last_error();
        st.channel = opt.channel;
        st.class_count = static_cast<int>(opt.class_names.size());
        st.fps = pipe->out_fps();
        st.latency_ms = pipe->latency_ms();
        st.last_frame_age_ms = pipe->last_frame_age_ms();
        st.running = pipe->running();
        st.track_enabled = pipe->track() && pipe->track()->enabled();
        out.push_back(std::move(st));
    }
    return out;
}

}
