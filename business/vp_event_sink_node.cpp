/**
 * @file vp_event_sink_node.cpp
 * @brief 事件出口：管线线程节拍入队，worker 写盘并 publish。
 */

#include "vp_event_sink_node.h"

#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "../services/event_hub.h"
#include "../utils/logger/vp_logger.h"

namespace vp_nodes {
namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        if (c == '\n') {
            out += "\\n";
            continue;
        }
        out.push_back(c);
    }
    return out;
}

std::string b64_encode(const unsigned char* data, size_t len) {
    static const char* kChars =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((len + 2) / 3 * 4);
    unsigned char a3[3];
    unsigned char a4[4];
    size_t i = 0;
    while (len--) {
        a3[i++] = *(data++);
        if (i == 3) {
            a4[0] = (a3[0] & 0xfc) >> 2;
            a4[1] = ((a3[0] & 0x03) << 4) + ((a3[1] & 0xf0) >> 4);
            a4[2] = ((a3[1] & 0x0f) << 2) + ((a3[2] & 0xc0) >> 6);
            a4[3] = a3[2] & 0x3f;
            for (int j = 0; j < 4; ++j) out.push_back(kChars[a4[j]]);
            i = 0;
        }
    }
    if (i) {
        for (size_t j = i; j < 3; ++j) a3[j] = 0;
        a4[0] = (a3[0] & 0xfc) >> 2;
        a4[1] = ((a3[0] & 0x03) << 4) + ((a3[1] & 0xf0) >> 4);
        a4[2] = ((a3[1] & 0x0f) << 2) + ((a3[2] & 0xc0) >> 6);
        a4[3] = a3[2] & 0x3f;
        for (size_t j = 0; j < i + 1; ++j) out.push_back(kChars[a4[j]]);
        while (i++ < 3) out.push_back('=');
    }
    return out;
}

std::string mat_to_b64_jpg(const cv::Mat& img) {
    std::vector<uchar> buf;
    if (!cv::imencode(".jpg", img, buf) || buf.empty()) return {};
    return b64_encode(buf.data(), buf.size());
}

void append_map_counts(std::ostringstream& oss, const std::map<std::string, int>& m) {
    bool first = true;
    for (const auto& kv : m) {
        if (!first) oss << ',';
        first = false;
        oss << '"' << json_escape(kv.first) << "\":" << kv.second;
    }
}

}  // namespace

vp_event_sink_node::vp_event_sink_node(const std::string& node_name)
    : vp_event_sink_node(node_name, Config{}) {}

vp_event_sink_node::vp_event_sink_node(const std::string& node_name, Config config)
    : vp_node(node_name), config_(std::move(config)) {
    worker_ = std::thread(&vp_event_sink_node::worker_loop, this);
    initialized();
}

vp_event_sink_node::~vp_event_sink_node() {
    worker_alive_ = false;
    job_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    deinitialized();
}

void vp_event_sink_node::set_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.enabled = enabled;
}

bool vp_event_sink_node::enabled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.enabled;
}

void vp_event_sink_node::configure(Config config) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = std::move(config);
}

vp_event_sink_node::Config vp_event_sink_node::config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

std::string vp_event_sink_node::latest_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_json_;
}

std::shared_ptr<vp_objects::vp_meta> vp_event_sink_node::handle_frame_meta(
    std::shared_ptr<vp_objects::vp_frame_meta> meta) {
    if (!meta) return meta;

    Config cfg;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cfg = config_;
    }
    if (!cfg.enabled) return meta;
    if (meta->detections.empty()) return meta;  // 无目标不触发事件

    // 节拍：存图间隔 / 推送间隔；存图时一定推送
    const auto now = std::chrono::steady_clock::now();
    bool persist = false;
    bool publish = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const double since_save =
            std::chrono::duration<double>(now - last_save_).count();
        const auto since_push =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_push_).count();
        persist = since_save >= cfg.save_interval_sec;
        publish = persist ||
            (cfg.push_interval_ms > 0 && since_push >= cfg.push_interval_ms);
        if (publish) last_push_ = now;
        if (persist) last_save_ = now;
    }
    if (!publish) return meta;

    cv::Mat origin = meta->frame;
    cv::Mat annotated = meta->osd_frame.empty() ? meta->frame : meta->osd_frame;
    if (annotated.empty()) {
        annotated = cv::Mat();
        origin = cv::Mat();
        persist = false;
    }

    Job job;
    job.persist = persist;
    if (!annotated.empty()) job.annotated = annotated.clone();
    if (persist && !origin.empty()) job.origin = origin.clone();
    else if (persist && !annotated.empty()) job.origin = annotated.clone();
    job.cfg = cfg;
    job.snap.detections = meta->detections;
    job.snap.frame_w = annotated.empty()
        ? (meta->original_width > 0 ? meta->original_width : 0)
        : annotated.cols;
    job.snap.frame_h = annotated.empty()
        ? (meta->original_height > 0 ? meta->original_height : 0)
        : annotated.rows;

    {
        // 背压：队列最多 4 个任务，满则丢最旧，保证推流线程不被写盘拖死
        std::lock_guard<std::mutex> lock(job_mutex_);
        if (jobs_.size() >= 4) jobs_.pop_front();
        jobs_.push_back(std::move(job));
    }
    job_cv_.notify_one();
    return meta;
}

void vp_event_sink_node::worker_loop() {
    while (worker_alive_.load()) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(job_mutex_);
            job_cv_.wait(lock, [&] { return !worker_alive_.load() || !jobs_.empty(); });
            if (!worker_alive_.load() && jobs_.empty()) break;
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        try {
            process_job(std::move(job));
        } catch (const std::exception& e) {
            VP_ERROR(std::string("[event_sink] ") + e.what());
        }
    }
}

void vp_event_sink_node::process_job(Job job) {
    namespace fs = std::filesystem;
    std::string url;
    std::string origin_url;
    uintmax_t filesize = 0;

    // 落盘：./{task_id}/{epoch_ms}.jpg 与 *_origin.jpg
    if (job.persist && !job.annotated.empty()) {
        const auto sys_now = std::chrono::system_clock::now();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            sys_now.time_since_epoch())
                            .count();
        const std::string task = job.cfg.task_id.empty() ? "default" : job.cfg.task_id;
        const fs::path dir = fs::path("./") / task;
        fs::create_directories(dir);
        const std::string id = std::to_string(ms);
        const fs::path full = dir / (id + ".jpg");
        const fs::path origin_full = dir / (id + "_origin.jpg");
        if (!cv::imwrite(full.string(), job.annotated)) {
            VP_ERROR("[event_sink] imwrite failed: " + full.string());
            return;
        }
        if (!job.origin.empty()) cv::imwrite(origin_full.string(), job.origin);
        else cv::imwrite(origin_full.string(), job.annotated);
        std::error_code ec;
        filesize = fs::file_size(full, ec);
        const std::string prefix = job.cfg.image_url_prefix;
        const std::string rel = task + "/" + id + ".jpg";
        const std::string rel_o = task + "/" + id + "_origin.jpg";
        url = prefix;
        if (!prefix.empty() && prefix.back() != '/') url.push_back('/');
        url += rel;
        origin_url = prefix;
        if (!prefix.empty() && prefix.back() != '/') origin_url.push_back('/');
        origin_url += rel_o;
    }

    std::string b64;
    if (!job.annotated.empty()) {
        cv::Mat thumb;
        cv::resize(job.annotated, thumb, cv::Size(16, 9));
        b64 = mat_to_b64_jpg(thumb);
    }

    const std::string json = build_json(job, url, origin_url, filesize, b64);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_json_ = json;
    }
    vp_services::EventHub::instance().publish(job.cfg.output_url, json);
}

std::string vp_event_sink_node::build_json(const Job& job,
                                          const std::string& url,
                                          const std::string& origin_url,
                                          uintmax_t filesize,
                                          const std::string& b64_thumb) {
    const auto& cfg = job.cfg;
    const auto& snap = job.snap;

    std::map<std::string, int> class_count;
    for (const auto& d : snap.detections) {
        const std::string name = d.label.empty() ? std::to_string(d.class_id) : d.label;
        class_count[name]++;
    }

    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_now{};
#ifdef _WIN32
    localtime_s(&tm_now, &tt);
#else
    localtime_r(&tt, &tm_now);
#endif
    std::ostringstream oss_d;
    oss_d << std::put_time(&tm_now, "%Y-%m-%d %H:%M:%S") << '.'
          << std::setw(3) << std::setfill('0') << ms.count();

    std::ostringstream oss;
    oss << '{';
    oss << "\"drone_id\":\"" << json_escape(cfg.device_sn) << "\",";
    oss << "\"output_url\":\"" << json_escape(cfg.output_url) << "\",";
    oss << "\"task_id\":\"" << json_escape(cfg.task_id) << "\",";
    oss << "\"date_time\":\"" << oss_d.str() << "\",";
    oss << "\"URL\":\"" << json_escape(url) << "\",";
    oss << "\"origin_Url\":\"" << json_escape(origin_url) << "\",";
    oss << "\"Filesize\":" << filesize << ',';
    oss << "\"filePixels\":\"" << snap.frame_w << '*' << snap.frame_h << "\",";
    if (!b64_thumb.empty()) {
        oss << "\"base64_image\":\"data:image/jpeg;base64," << b64_thumb << "\",";
    } else {
        oss << "\"base64_image\":\"\",";
    }

    oss << "\"detections\":[";
    for (size_t i = 0; i < snap.detections.size(); ++i) {
        const auto& d = snap.detections[i];
        if (i) oss << ',';
        const std::string name = d.label.empty() ? std::to_string(d.class_id) : d.label;
        oss << '{'
            << "\"class_name\":\"" << json_escape(name) << "\","
            << "\"confidence\":" << d.score << ','
            << "\"x\":" << d.x << ",\"y\":" << d.y << ','
            << "\"width\":" << d.width << ",\"height\":" << d.height << ','
            << "\"algCode\":0";
        if (cfg.track_enabled && d.track_id >= 0) {
            oss << ",\"track_id\":" << d.track_id;
        }
        if (cfg.geo_enabled && d.geo_valid) {
            oss << ",\"latitude\":" << d.latitude << ",\"longitude\":" << d.longitude;
        }
        oss << '}';
    }
    oss << "],";

    if (class_count.empty()) {
        oss << "\"counts\":0";
    } else {
        oss << "\"counts\":{";
        append_map_counts(oss, class_count);
        oss << '}';
    }
    oss << '}';
    return oss.str();
}

}
