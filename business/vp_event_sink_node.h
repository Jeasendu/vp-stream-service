#pragma once

/**
 * @file vp_event_sink_node.h
 * @brief 事件出口节点：节拍控制 → 异步存图 → 组 JSON → EventHub。
 *
 * 管线线程只做节拍判断与入队（队列上限 4，满则丢最旧），
 * 编码/写盘/广播在独立 worker 线程，避免阻塞推流。
 */

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "../nodes/vp_node.h"
#include "../objects/vp_detection.h"

namespace vp_nodes {

    class vp_event_sink_node final : public vp_node {
    public:
        struct Config {
            std::string task_id;
            std::string output_url;
            std::string device_sn;
            std::string image_url_prefix = "http://127.0.0.1:8000/files";
            double save_interval_sec = 10.0;   ///< 落盘节拍（秒）
            int push_interval_ms = 10000;      ///< 推送节拍（毫秒）；存图时也会推
            bool enabled = true;
            bool track_enabled = true;         ///< 影响 JSON 是否带 track_id 语义
            bool geo_enabled = false;
        };

        explicit vp_event_sink_node(const std::string& node_name);
        vp_event_sink_node(const std::string& node_name, Config config);
        ~vp_event_sink_node() override;

        void set_enabled(bool enabled);
        bool enabled() const;
        void configure(Config config);
        Config config() const;
        /** 最近一次成功发出的事件 JSON（供 /event/latest 回退） */
        std::string latest_json() const;

    protected:
        std::shared_ptr<vp_objects::vp_meta> handle_frame_meta(
            std::shared_ptr<vp_objects::vp_frame_meta> meta) override;

    private:
        struct Snapshot {
            std::vector<vp_objects::vp_detection> detections;
            int frame_w = 0;
            int frame_h = 0;
        };

        struct Job {
            cv::Mat annotated;   ///< OSD 图（推流画面拷贝）
            cv::Mat origin;      ///< 原图（仅 persist 时）
            bool persist = false;
            Snapshot snap;
            Config cfg;
        };

        void worker_loop();
        void process_job(Job job);
        static std::string build_json(const Job& job,
                                      const std::string& url,
                                      const std::string& origin_url,
                                      uintmax_t filesize,
                                      const std::string& b64_thumb);

        mutable std::mutex mutex_;
        Config config_;
        std::string latest_json_;
        std::chrono::steady_clock::time_point last_save_{};
        std::chrono::steady_clock::time_point last_push_{};

        std::mutex job_mutex_;
        std::condition_variable job_cv_;
        std::deque<Job> jobs_;             ///< 上限 4，背压时丢最旧
        std::atomic<bool> worker_alive_{true};
        std::thread worker_;
    };

}
