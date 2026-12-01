#pragma once

/**
 * @file http_api.h
 * @brief vp_service HTTP 控制面（独立线程 listen）。
 *
 * POST / 按 flag 分发：
 *   0 开流 / 1 停流 / 2 热切模型 / 7 跟踪开关 / 11·12 MQTT+geo（可选）
 *
 * GET：
 *   /health /streams /models /event/latest /sse|/events /files
 */

#include <atomic>
#include <memory>
#include <string>
#include <thread>

namespace vp_services {

    class HttpApi {
    public:
        struct Options {
            std::string host = "0.0.0.0";
            int port = 8085;
            std::string default_model = "./models/models_vehicle.onnx";  ///< flag0 未指定模型时用
            std::string decoder;   ///< 透传给各路 Options；空=节点默认
            std::string encoder;
            int bitrate = 4000;
        };

        explicit HttpApi(Options options);
        ~HttpApi();

        void start();  ///< 启动监听线程；listen 失败只打日志
        void stop();   ///< stop httplib 并 join 线程

    private:
        Options options_;
        std::atomic<bool> running_{false};
        std::thread thread_;
        void* server_ = nullptr;  ///< 实际类型 httplib::Server*，避免头文件泄漏依赖
    };

}
