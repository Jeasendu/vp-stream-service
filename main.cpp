#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#include <gst/gst.h>

#include "nodes/vp_rtsp_src_node.h"
#include "nodes/vp_rtmp_src_node.h"
#include "nodes/vp_rtmp_des_node.h"
#include "inference/vp_yolo11_ort_node.h"
#include "draw/vp_box_draw_node.h"
#include "utils/vp_gst_codec.h"

/*
* ## 拉流 -> YOLOv11 检测 -> 画框 -> 推流 ##
*
*   拉流节点 (rtsp/rtmp) --> 推理节点 --> 画图节点 --> rtmp 推流节点
*
* 用法:
*   ./vp_relay <拉流地址> <rtmp推流地址> [ONNX模型路径]
*   ./vp_relay rtsp://admin:12345@192.168.1.10:554/stream rtmp://192.168.1.20/live/det ./yolo11n.onnx
*/

namespace {
    // 默认 ONNX 模型路径，可被命令行第 3 个参数覆盖。
    const std::string default_model = "./models_vehicle.onnx";
    const int gpu_id = 0;
    const float conf_threshold = 0.25f;
    const float nms_threshold = 0.45f;
    const int target_kbps = 20000;
    // 类别名按模型顺序填写；留空则自动用 cls0/cls1/...
    const std::vector<std::string> class_names = {};

    // 收到退出信号后置为 true
    std::atomic<bool> g_quit{false};

    void on_signal(int) {
        g_quit = true;
    }

    bool starts_with(const std::string& value, const std::string& prefix) {
        return value.compare(0, prefix.size(), prefix) == 0;
    }
}

int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 4) {
        std::cerr << "usage: " << argv[0]
                  << " <pull_url (rtsp://... | rtmp://...)> <push_rtmp_url> [onnx_model_path]"
                  << std::endl;
        return 1;
    }
    const std::string pull_url = argv[1];
    const std::string push_url = argv[2];
    const std::string model_path = (argc >= 4) ? argv[3] : default_model;

    const bool pull_rtsp = starts_with(pull_url, "rtsp://");
    const bool pull_rtmp = starts_with(pull_url, "rtmp://");
    if (!pull_rtsp && !pull_rtmp) {
        std::cerr << "pull url must start with rtsp:// or rtmp://, got: " << pull_url << std::endl;
        return 1;
    }
    if (!starts_with(push_url, "rtmp://")) {
        std::cerr << "push url must start with rtmp://, got: " << push_url << std::endl;
        return 1;
    }

    VP_SET_LOG_INCLUDE_CODE_LOCATION(false);
    VP_SET_LOG_INCLUDE_THREAD_ID(false);
    VP_SET_LOG_LEVEL(vp_utils::vp_log_level::INFO);
    VP_LOGGER_INIT();

#ifdef VP_GST_LIBDIR
    {
        // 插件目录只留 1.26，避免再扫到系统 1.20 的 nvh264enc（没有 preset=p4）。
        const std::string plug = std::string(VP_GST_LIBDIR) + "/gstreamer-1.0";
        setenv("GST_PLUGIN_SYSTEM_PATH", plug.c_str(), 1);
        setenv("GST_PLUGIN_PATH", plug.c_str(), 1);
        // 外部 scanner 是另一个进程，看不到本进程已经加载的 1.26 库。放在进程内扫描。
        setenv("GST_REGISTRY_FORK", "no", 1);
        unsetenv("GST_PLUGIN_SCANNER");
        const char* home = std::getenv("HOME");
        const std::string regdir = std::string(home ? home : "/tmp") + "/.cache/vp_relay";
        mkdir(regdir.c_str(), 0755);
        const std::string registry = regdir + "/registry-1.26.bin";
        setenv("GST_REGISTRY", registry.c_str(), 1);
    }
#endif
    gst_init(&argc, &argv);
    const vp_utils::GstCodecChoice codec = vp_utils::pick_gst_codec(target_kbps);
    VP_INFO(std::string("[relay] codec=") + codec.name +
            " decoder=[" + codec.decoder + "] encoder=[" + codec.encoder +
            "] bitrate=" + std::to_string(codec.bitrate));
#ifdef VP_GPU_PIPE
    if (codec.decoder.find("nvh264dec") != std::string::npos &&
        codec.encoder.find("nvh264enc") != std::string::npos) {
        VP_INFO("[relay] frame path=GPU (decode, preprocess, infer, nms, draw, encode)");
    }
#endif

    // 创建节点
    const int channel = 0;
    std::shared_ptr<vp_nodes::vp_src_node> src;
    if (pull_rtsp) {
        src = std::make_shared<vp_nodes::vp_rtsp_src_node>("rtsp_src_0", channel, pull_url, 1.0f, codec.decoder);
    }
    else {
        src = std::make_shared<vp_nodes::vp_rtmp_src_node>("rtmp_src_0", channel, pull_url, 1.0f, codec.decoder);
    }
    auto infer = std::make_shared<vp_nodes::vp_yolo11_ort_node>(
        "yolo11_ort_0", model_path, class_names, gpu_id, conf_threshold, nms_threshold);
    auto draw = std::make_shared<vp_nodes::vp_box_draw_node>("box_draw_0");
    // 推流分辨率保持和源一致；osd=true 推画框图
    auto des = std::make_shared<vp_nodes::vp_rtmp_des_node>("rtmp_des_0", channel, push_url, vp_objects::vp_size(), codec.bitrate, true, codec.encoder);

    // 搭建 pipeline: 拉流 -> 推理 -> 画图 -> 推流
    infer->attach_to({src});
    draw->attach_to({infer});
    des->attach_to({draw});

    // 注意: vp_rtmp_des_node 会在推流地址末尾追加 "_<通道号>"，实际地址以这里打印的为准。
    VP_INFO("[relay] pull from: " + src->to_string());
    VP_INFO("[relay] model:     " + model_path);
    VP_INFO("[relay] push to:   " + des->to_string());

    // 开始拉流，源节点在调用 start() 之前不会工作
    src->start();

    // 一直运行，直到收到 Ctrl+C 或 kill
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    while (!g_quit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    VP_INFO("[relay] exiting...");
    // 拆掉 pipeline，之后各节点析构时停止各自的线程
    src->detach_recursively();
    return 0;
}
