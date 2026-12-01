#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <thread>

#include <gst/gst.h>

#include "services/event_hub.h"
#include "services/http_api.h"
#include "services/stream_pipeline.h"
#include "utils/logger/vp_logger.h"
#include "utils/vp_gst_codec.h"
#ifdef VP_WITH_MQTT
#include "telemetry/mqtt_module.h"
#endif

/*
 * vp_service — 多路业务入口
 *
 * 端口：HTTP :8085（可改） / WS :9100（VP_WS_PORT） / SSE /sse|/events
 * 管线：flag0 开流 → yolo → track → draw → event_sink → rtmp
 * 控制：flag1 停流 / flag2 热切模型 / flag7 跟踪；多路键 = output_url
 *
 * 用法：./vp_service [listen_port] [default_onnx]
 */

namespace {
    std::atomic<bool> g_quit{false};
    void on_signal(int) { g_quit = true; }
}

int main(int argc, char* argv[]) {
    const int port = (argc >= 2) ? std::atoi(argv[1]) : 8085;
    const std::string model = (argc >= 3) ? argv[2] : "./models/models_vehicle.onnx";

    VP_SET_LOG_INCLUDE_CODE_LOCATION(false);
    VP_SET_LOG_INCLUDE_THREAD_ID(false);
    VP_SET_LOG_LEVEL(vp_utils::vp_log_level::INFO);
    VP_LOGGER_INIT();

#ifdef VP_GST_LIBDIR
    // 指向自编译 GStreamer（含 nv* 插件），并固定 registry，避免扫描器踩坑
    {
        const std::string plug = std::string(VP_GST_LIBDIR) + "/gstreamer-1.0";
        setenv("GST_PLUGIN_SYSTEM_PATH", plug.c_str(), 1);
        setenv("GST_PLUGIN_PATH", plug.c_str(), 1);
        setenv("GST_REGISTRY_FORK", "no", 1);
        unsetenv("GST_PLUGIN_SCANNER");
        const char* home = std::getenv("HOME");
        const std::string regdir = std::string(home ? home : "/tmp") + "/.cache/vp_relay";
        mkdir(regdir.c_str(), 0755);
        setenv("GST_REGISTRY", (regdir + "/registry-1.26.bin").c_str(), 1);
    }
#endif
    gst_init(&argc, &argv);

#ifdef VP_WITH_MQTT
    // 启动时尝试连 MQTT；失败不阻断服务，可用 flag11 再配
    {
        mqtt_module::MQTTConfig mqtt_cfg;
        if (const char* host = std::getenv("VP_MQTT_HOST")) mqtt_cfg.host = host;
        if (const char* port = std::getenv("VP_MQTT_PORT")) mqtt_cfg.port = std::atoi(port);
        if (const char* user = std::getenv("VP_MQTT_USER")) mqtt_cfg.username = user;
        if (const char* pass = std::getenv("VP_MQTT_PASS")) mqtt_cfg.password = pass;
        if (const char* sn = std::getenv("VP_MQTT_SN")) mqtt_cfg.target_device_sn = sn;
        auto& mqtt = mqtt_module::getMQTTService();
        mqtt.setConfig(mqtt_cfg);
        if (mqtt.connect()) {
            VP_INFO("[service] MQTT connected " + mqtt_cfg.host + ":" +
                    std::to_string(mqtt_cfg.port));
        } else {
            VP_WARN("[service] MQTT connect failed, can reconfigure via flag11");
        }
    }
#endif

    const int ws_port = (std::getenv("VP_WS_PORT") ? std::atoi(std::getenv("VP_WS_PORT")) : 9100);
    vp_services::EventHub::instance().start(ws_port);

    // 与 vp_relay 相同：自动选 NVDEC/NVENC；环境变量可覆盖。
    // 若不选 nvh264dec，会走 OpenCV CAP_GSTREAMER+avdec，部分 RTMP 源易失败。
    const auto codec = vp_utils::pick_gst_codec(20000);
    vp_services::HttpApi::Options opt;
    opt.port = port;
    opt.default_model = model;
    opt.decoder = codec.decoder;
    opt.encoder = codec.encoder;
    opt.bitrate = codec.bitrate;
    if (const char* d = std::getenv("VP_DECODER")) opt.decoder = d;
    if (const char* e = std::getenv("VP_ENCODER")) opt.encoder = e;
    if (const char* b = std::getenv("VP_BITRATE")) opt.bitrate = std::atoi(b);

    vp_services::HttpApi api(opt);
    api.start();
    VP_INFO(std::string("[service] codec=") + codec.name +
            " decoder=[" + opt.decoder + "] encoder=[" + opt.encoder +
            "] bitrate=" + std::to_string(opt.bitrate));
#ifdef VP_GPU_PIPE
    if (opt.decoder.find("nvh264dec") != std::string::npos) {
        VP_INFO("[service] frame path=GPU when decoder=nvh264dec");
    }
#endif
    VP_INFO("[service] vp_service ready on :" + std::to_string(port) +
            " ws=:" + std::to_string(ws_port) +
            " model=" + model);

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    while (!g_quit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    // 顺序：先停流（拆 GStreamer/ORT），再停 HTTP / 事件总线
    VP_INFO("[service] exiting...");
    vp_services::StreamRegistry::instance().stop_all();
    api.stop();
    vp_services::EventHub::instance().stop();
    return 0;
}
