#pragma once

/**
 * @file event_hub.h
 * @brief 全局事件总线：WS + SSE + 按 output_url 缓存最近一条 JSON。
 *
 * 对齐原 luogang：WS 默认 :9100；SSE 走 HTTP /sse|/events。
 * publish 由 event_sink 工作线程调用，内部短暂持锁后广播。
 */

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace vp_services {

    class EventHub {
    public:
        static EventHub& instance();

        void start(int ws_port = 9100);
        void stop();

        /** 发布事件 JSON；同时写入 latest_[output_url] */
        void publish(const std::string& output_url, const std::string& json);

        std::string latest(const std::string& output_url) const;
        int ws_port() const { return ws_port_.load(); }

        /**
         * SSE：每个订阅者一个队列。
         * wait_sse 超时返回空串（心跳）；hub 停止返回 false。
         */
        using SseQueue = std::shared_ptr<std::deque<std::string>>;
        SseQueue subscribe_sse();
        void unsubscribe_sse(const SseQueue& q);
        bool wait_sse(const SseQueue& q, std::string& out, int timeout_ms = 15000);

    private:
        EventHub() = default;
        void ws_thread_main();
        void broadcast_locked(const std::string& json);  ///< 调用方已持 mutex_

        mutable std::mutex mutex_;
        std::unordered_map<std::string, std::string> latest_;
        std::vector<SseQueue> sse_clients_;
        std::condition_variable sse_cv_;

        std::atomic<bool> running_{false};
        std::atomic<int> ws_port_{9100};
        std::thread ws_thread_;
        int listen_fd_ = -1;

        std::vector<int> ws_clients_;  ///< 已完成握手的 socket fd
    };

}
