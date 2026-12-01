/**
 * @file http_api.cpp
 * @brief HTTP 路由与 flag 分发。
 *
 * 注意：当前用正则抽 JSON 字段，只覆盖平面字符串/数字/布尔；
 * 复杂嵌套请后续换成正式 JSON 库。
 */

#include "http_api.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../third_party_httplib.h"
#include "../utils/logger/vp_logger.h"
#include "event_hub.h"
#include "model_catalog.h"
#include "stream_pipeline.h"
#ifdef VP_WITH_MQTT
#include "../telemetry/mqtt_module.h"
#endif

namespace vp_services {
namespace {

// ---- 轻量 JSON 字段抽取（非完整解析器）----

std::string json_get_string(const std::string& body, const std::string& key) {
    const std::regex re("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
    std::smatch m;
    if (std::regex_search(body, m, re)) return m[1].str();
    return {};
}

int json_get_int(const std::string& body, const std::string& key, int fallback) {
    const std::regex re("\"" + key + "\"\\s*:\\s*(-?[0-9]+)");
    std::smatch m;
    if (std::regex_search(body, m, re)) return std::stoi(m[1].str());
    return fallback;
}

bool json_get_bool(const std::string& body, const std::string& key, bool fallback) {
    const std::regex re("\"" + key + "\"\\s*:\\s*(true|false)");
    std::smatch m;
    if (std::regex_search(body, m, re)) return m[1].str() == "true";
    return fallback;
}

double json_get_double(const std::string& body, const std::string& key, double fallback) {
    const std::regex re("\"" + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)");
    std::smatch m;
    if (std::regex_search(body, m, re)) return std::stod(m[1].str());
    return fallback;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

}

HttpApi::HttpApi(Options options) : options_(std::move(options)) {}

HttpApi::~HttpApi() {
    stop();
}

void HttpApi::start() {
    if (running_.exchange(true)) return;
    thread_ = std::thread([this]() {
        auto* svr = new httplib::Server();
        server_ = svr;

        // 允许直接打开 frontend/index.html（file://）或其它源跨域调 API
        svr->set_default_headers({
            {"Access-Control-Allow-Origin", "*"},
            {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
            {"Access-Control-Allow-Headers", "Content-Type"},
        });
        svr->set_pre_routing_handler(
            [](const httplib::Request& req, httplib::Response& res) {
                if (req.method == "OPTIONS") {
                    res.status = 204;
                    return httplib::Server::HandlerResponse::Handled;
                }
                return httplib::Server::HandlerResponse::Unhandled;
            });

        // 可选 Web 控制台：存在 frontend/index.html 时挂到 /console/
        // 注意：挂载后 GET / 会重定向；控制 API 仍是 POST /
        const char* frontend_env = std::getenv("VP_FRONTEND_DIR");
        const std::string frontend_dir = frontend_env ? frontend_env : "./frontend";
        std::error_code frontend_error;
        if (std::filesystem::is_regular_file(
                std::filesystem::path(frontend_dir) / "index.html", frontend_error) &&
            svr->set_mount_point("/console", frontend_dir)) {
            svr->Get("/", [](const httplib::Request&, httplib::Response& res) {
                res.set_redirect("/console/");
            });
            VP_INFO("[http] web console: /console/");
        }

        // ---------- 辅助 GET ----------
        svr->Get("/health", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(
                "{\"status\":\"ok\",\"ws_port\":" +
                    std::to_string(EventHub::instance().ws_port()) + "}",
                "application/json");
        });

        svr->Get("/streams", [](const httplib::Request&, httplib::Response& res) {
            auto statuses = StreamRegistry::instance().list_status();
            std::ostringstream oss;
            oss << "{\"streams\":[";
            for (size_t i = 0; i < statuses.size(); ++i) {
                const auto& s = statuses[i];
                if (i) oss << ',';
                oss << '{'
                    << "\"output_url\":\"" << json_escape(s.output_url) << "\","
                    << "\"push_url\":\"" << json_escape(s.push_url) << "\","
                    << "\"input_url\":\"" << json_escape(s.input_url) << "\","
                    << "\"task_id\":\"" << json_escape(s.task_id) << "\","
                    << "\"model_id\":\"" << json_escape(s.model_id) << "\","
                    << "\"model_path\":\"" << json_escape(s.model_path) << "\","
                    << "\"channel\":" << s.channel << ','
                    << "\"classes\":" << s.class_count << ','
                    << "\"health\":\"" << json_escape(s.health) << "\","
                    << "\"fps\":" << s.fps << ','
                    << "\"latency_ms\":" << s.latency_ms << ','
                    << "\"last_frame_age_ms\":" << s.last_frame_age_ms << ','
                    << "\"running\":" << (s.running ? "true" : "false") << ','
                    << "\"track_enabled\":" << (s.track_enabled ? "true" : "false");
                if (!s.error.empty()) {
                    oss << ",\"error\":\"" << json_escape(s.error) << '"';
                }
                oss << '}';
            }
            oss << "]}";
            res.set_content(oss.str(), "application/json");
        });

        // 模型目录（id / onnx / names / 中文类别）
        svr->Get("/models", [](const httplib::Request&, httplib::Response& res) {
            auto models = ModelCatalog::instance().list();
            std::ostringstream oss;
            oss << "{\"models_dir\":\"" << json_escape(ModelCatalog::instance().models_dir())
                << "\",\"models\":[";
            for (size_t i = 0; i < models.size(); ++i) {
                const auto& m = models[i];
                if (i) oss << ',';
                oss << "{\"id\":\"" << json_escape(m.id)
                    << "\",\"onnx\":\"" << json_escape(m.onnx_path)
                    << "\",\"names\":\"" << json_escape(m.names_path)
                    << "\",\"classes\":[";
                for (size_t c = 0; c < m.class_names.size(); ++c) {
                    if (c) oss << ',';
                    oss << '"' << json_escape(m.class_names[c]) << '"';
                }
                oss << "]}";
            }
            oss << "]}";
            res.set_content(oss.str(), "application/json");
        });

        // 轮询最近事件：优先 EventHub 缓存，否则读该路 event_sink
        svr->Get("/event/latest", [](const httplib::Request& req, httplib::Response& res) {
            const std::string output = req.get_param_value("output_url");
            if (output.empty()) {
                res.status = 400;
                res.set_content("{\"status\":\"error\",\"message\":\"need output_url\"}",
                                "application/json");
                return;
            }
            std::string json = EventHub::instance().latest(output);
            if (json.empty()) {
                auto pipe = StreamRegistry::instance().get(output);
                if (pipe && pipe->event_sink()) json = pipe->event_sink()->latest_json();
            }
            if (json.empty()) {
                res.status = 404;
                res.set_content("{\"status\":\"error\",\"message\":\"no event yet\"}",
                                "application/json");
                return;
            }
            res.set_content(json, "application/json");
        });

        // SSE：与 /events 同实现，兼容旧客户端路径
        auto sse_handler = [](const httplib::Request&, httplib::Response& res) {
            auto q = EventHub::instance().subscribe_sse();
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("Access-Control-Allow-Origin", "*");
            res.set_chunked_content_provider(
                "text/event-stream",
                [q](size_t, httplib::DataSink& sink) {
                    std::string msg;
                    if (!EventHub::instance().wait_sse(q, msg, 15000)) {
                        EventHub::instance().unsubscribe_sse(q);
                        return false;
                    }
                    if (msg.empty()) {
                        // 心跳
                        static const char* ping = ": ping\n\n";
                        return sink.write(ping, 8);
                    }
                    const std::string payload = "data: " + msg + "\n\n";
                    return sink.write(payload.data(), payload.size());
                },
                [q](bool) { EventHub::instance().unsubscribe_sse(q); });
        };
        svr->Get("/sse", sse_handler);
        svr->Get("/events", sse_handler);

        // 事件图：工作目录 ./{task_id}/*.jpg → /files/{task_id}/...
        svr->set_mount_point("/files", ".");

        // 单帧 JPEG 预览（控制台 <img> 轮询备用）
        svr->Get("/preview", [](const httplib::Request& req, httplib::Response& res) {
            const std::string output = req.get_param_value("output_url");
            if (output.empty()) {
                res.status = 400;
                res.set_content("{\"status\":\"error\",\"message\":\"need output_url\"}",
                                "application/json");
                return;
            }
            auto pipe = StreamRegistry::instance().get(output);
            std::vector<uint8_t> jpeg;
            if (!pipe || !pipe->copy_preview_jpeg(jpeg)) {
                res.status = 404;
                res.set_content("{\"status\":\"error\",\"message\":\"no preview yet\"}",
                                "application/json");
                return;
            }
            res.set_header("Cache-Control", "no-store");
            res.set_header("Access-Control-Allow-Origin", "*");
            res.set_content(std::string(jpeg.begin(), jpeg.end()), "image/jpeg");
        });

        // MJPEG：浏览器 <img src="/mjpeg?output_url=..."> 连续预览
        svr->Get("/mjpeg", [](const httplib::Request& req, httplib::Response& res) {
            const std::string output = req.get_param_value("output_url");
            if (output.empty()) {
                res.status = 400;
                res.set_content("{\"status\":\"error\",\"message\":\"need output_url\"}",
                                "application/json");
                return;
            }
            res.set_header("Cache-Control", "no-cache, no-store");
            res.set_header("Connection", "close");
            res.set_header("Access-Control-Allow-Origin", "*");
            res.set_header("Pragma", "no-cache");
            res.set_chunked_content_provider(
                "multipart/x-mixed-replace; boundary=frame",
                [output](size_t, httplib::DataSink& sink) {
                    std::vector<uint8_t> jpeg;
                    {
                        // 不在 sleep 期间持有 pipe，避免拖住析构 / 与 stop 交错
                        auto pipe = StreamRegistry::instance().get(output);
                        if (!pipe || !pipe->running()) {
                            return false;
                        }
                        pipe->copy_preview_jpeg(jpeg);
                    }
                    if (!jpeg.empty()) {
                        std::ostringstream hdr;
                        hdr << "--frame\r\n"
                            << "Content-Type: image/jpeg\r\n"
                            << "Content-Length: " << jpeg.size() << "\r\n\r\n";
                        const std::string h = hdr.str();
                        if (!sink.write(h.data(), h.size())) return false;
                        if (!sink.write(reinterpret_cast<const char*>(jpeg.data()),
                                        jpeg.size())) {
                            return false;
                        }
                        if (!sink.write("\r\n", 2)) return false;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(150));
                    return true;
                });
        });

        // ---------- POST / 控制面 ----------
        svr->Post("/", [this](const httplib::Request& req, httplib::Response& res) {
            try {
                const std::string& body = req.body;
                const std::string flag = json_get_string(body, "flag");
                const int flag_num = flag.empty() ? json_get_int(body, "flag", -1) : std::stoi(flag);

                // flag0：异步开流；响应含 push_url（实际推流地址）
                if (flag_num == 0) {
                    StreamPipeline::Options opt;
                    opt.input_url = json_get_string(body, "video_file");
                    opt.output_url = json_get_string(body, "output_url");
                    opt.task_id = json_get_string(body, "task_id");
                    // 模型：model_id|type 或 model|model_path；皆空则用启动默认 onnx
                    opt.model_id = json_get_string(body, "model_id");
                    if (opt.model_id.empty()) opt.model_id = json_get_string(body, "type");
                    opt.model_path = json_get_string(body, "model");
                    if (opt.model_path.empty()) opt.model_path = json_get_string(body, "model_path");
                    if (opt.model_id.empty() && opt.model_path.empty()) {
                        opt.model_path = options_.default_model;
                    }
                    opt.device_sn = json_get_string(body, "device_sn");
                    if (opt.device_sn.empty()) opt.device_sn = json_get_string(body, "sn");
                    opt.decoder = options_.decoder;
                    opt.encoder = options_.encoder;
                    opt.bitrate = options_.bitrate;
                    if (opt.input_url.empty() || opt.output_url.empty() || opt.task_id.empty()) {
                        throw std::runtime_error("flag0 需要 video_file / output_url / task_id");
                    }
                    bool created = false;
                    auto pipe = StreamRegistry::instance().start(opt, &created);
                    const auto& po = pipe->options();
                    const std::string push = pipe->actual_output_url();
                    const std::string health = pipe->health();
                    res.set_content(
                        std::string("{\"status\":\"") + (created ? "Starting" : "AlreadyRunning") +
                        "\",\"task_id\":\"" + json_escape(po.task_id) +
                        "\",\"output_url\":\"" + json_escape(po.output_url) +
                        "\",\"push_url\":\"" + json_escape(push) +
                        "\",\"channel\":" + std::to_string(po.channel) +
                        ",\"model\":\"" + json_escape(po.model_id.empty()
                            ? po.model_path
                            : po.model_id) +
                        "\",\"model_path\":\"" + json_escape(po.model_path) +
                        "\",\"classes\":" +
                        std::to_string(po.class_names.size()) +
                        ",\"health\":\"" + json_escape(health) +
                        "\",\"running\":" + (pipe->running() ? "true" : "false") + "}",
                        "application/json");
                    return;
                }

                // flag1：停流（channel 映射保留，同 output_url 再开 push_url 不变）
                if (flag_num == 1) {
                    const std::string output = json_get_string(body, "output_url");
                    if (!StreamRegistry::instance().stop(output)) {
                        throw std::runtime_error("找不到 output_url");
                    }
                    res.set_content("{\"status\":\"Stop\"}", "application/json");
                    return;
                }

                // 以下 flag 均需已存在的流
                const std::string output = json_get_string(body, "output_url");
                auto pipe = StreamRegistry::instance().get(output);
                if (!pipe) throw std::runtime_error("找不到 output_url");

                // flag2：同流热切模型（reload ONNX，并 reset 跟踪）
                if (flag_num == 2) {
                    std::string key = json_get_string(body, "model_id");
                    if (key.empty()) key = json_get_string(body, "type");
                    if (key.empty()) key = json_get_string(body, "model");
                    if (key.empty()) key = json_get_string(body, "model_path");
                    if (key.empty()) throw std::runtime_error("flag2 需要 model_id / model / type");
                    pipe->switch_model(key);
                    res.set_content(
                        "{\"status\":\"Update\",\"output_url\":\"" + json_escape(output) +
                        "\",\"model\":\"" + json_escape(pipe->options().model_id) +
                        "\",\"onnx\":\"" + json_escape(pipe->options().model_path) +
                        "\",\"classes\":" +
                        std::to_string(pipe->options().class_names.size()) + "}",
                        "application/json");
                    return;
                }

                // flag7：跟踪开关（默认开流即跟踪）
                if (flag_num == 7) {
                    const bool enabled = json_get_bool(body, "track_enabled",
                        json_get_bool(body, "enabled", true));
                    pipe->track()->set_enabled(enabled);
                    pipe->sync_event_sink_config();
                    res.set_content(
                        std::string("{\"status\":\"track_updated\",\"track_enabled\":") +
                            (enabled ? "true" : "false") + "}",
                        "application/json");
                    return;
                }

#ifdef VP_WITH_MQTT
                if (flag_num == 11) {
                    const std::string op = json_get_string(body, "mqtt_operation");
                    auto& mqtt = mqtt_module::getMQTTService();
                    if (op == "get_status" || op.empty()) {
                        const std::string sn = json_get_string(body, "device_sn");
                        auto st = sn.empty() ? mqtt.getCurrentStatus() : mqtt.getCurrentStatus(sn);
                        std::ostringstream oss;
                        oss << "{\"status\":\"ok\",\"connected\":"
                            << (mqtt.isConnected() ? "true" : "false")
                            << ",\"device_sn\":\"" << json_escape(st.device_sn)
                            << "\",\"online\":" << (st.is_online ? "true" : "false")
                            << ",\"lat\":" << st.coordinates.latitude
                            << ",\"lon\":" << st.coordinates.longitude
                            << ",\"alt\":" << st.coordinates.altitude << "}";
                        res.set_content(oss.str(), "application/json");
                        return;
                    }
                    if (op == "configure" || op == "connect") {
                        mqtt_module::MQTTConfig cfg = mqtt.getConfig();
                        const std::string host = json_get_string(body, "host");
                        if (!host.empty()) cfg.host = host;
                        cfg.port = json_get_int(body, "port", cfg.port);
                        const std::string user = json_get_string(body, "username");
                        if (!user.empty()) cfg.username = user;
                        const std::string pass = json_get_string(body, "password");
                        if (!pass.empty()) cfg.password = pass;
                        const std::string sn = json_get_string(body, "device_sn");
                        if (!sn.empty()) cfg.target_device_sn = sn;
                        mqtt.setConfig(cfg);
                        if (!mqtt.isConnected()) mqtt.connect();
                        if (!sn.empty()) {
                            mqtt.switchDevice(sn);
                            if (pipe->geo()) pipe->geo()->set_device_sn(sn);
                        }
                        res.set_content("{\"status\":\"mqtt_updated\"}", "application/json");
                        return;
                    }
                    throw std::runtime_error("flag11 需要 mqtt_operation=get_status|configure");
                }

                if (flag_num == 12) {
                    if (!pipe->geo()) throw std::runtime_error("geo 节点不可用");
                    auto cfg = pipe->geo()->config();
                    cfg.base_hfov = json_get_double(body, "base_hfov", cfg.base_hfov);
                    cfg.target_alt = json_get_double(body, "target_alt", cfg.target_alt);
                    cfg.max_pose_age_ms = json_get_double(body, "max_pose_age_ms", cfg.max_pose_age_ms);
                    const std::string anchor = json_get_string(body, "pixel_anchor");
                    if (!anchor.empty()) cfg.pixel_anchor = anchor;
                    cfg.enabled = json_get_bool(body, "enabled", true);
                    pipe->geo()->configure(cfg);
                    pipe->geo()->set_enabled(cfg.enabled);
                    const std::string sn = json_get_string(body, "device_sn");
                    if (!sn.empty()) pipe->geo()->set_device_sn(sn);
                    pipe->sync_event_sink_config();
                    auto snap = pipe->geo()->snapshot();
                    res.set_content(
                        "{\"status\":\"geo_updated\",\"geo_status\":\"" +
                            json_escape(snap.status) +
                            "\",\"ws_port\":" +
                            std::to_string(EventHub::instance().ws_port()) + "}",
                        "application/json");
                    return;
                }
#else
                if (flag_num == 11 || flag_num == 12) {
                    throw std::runtime_error("本构建未启用 MQTT/geo，请安装 libmosquittopp-dev libjsoncpp-dev 后 -DVP_WITH_MQTT=ON");
                }
#endif

                throw std::runtime_error("不支持的 flag: " + std::to_string(flag_num));
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(std::string("{\"status\":\"error\",\"message\":\"") +
                                    json_escape(e.what()) + "\"}",
                                "application/json");
            }
        });

        VP_INFO("[http] listen " + options_.host + ":" + std::to_string(options_.port));
        if (!svr->listen(options_.host.c_str(), options_.port)) {
            VP_ERROR("[http] listen failed");
        }
        delete svr;
        server_ = nullptr;
        running_ = false;
    });
}

void HttpApi::stop() {
    if (auto* svr = static_cast<httplib::Server*>(server_)) {
        svr->stop();
    }
    if (thread_.joinable()) thread_.join();
    running_ = false;
}

}
