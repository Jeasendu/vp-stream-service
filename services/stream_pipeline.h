#pragma once

/**
 * @file stream_pipeline.h
 * @brief 单路视频分析管线 + 多路注册表。
 *
 * 管线顺序：
 *   src → yolo → track → [geo] → draw → event_sink → rtmp_des
 *
 * 约定：
 * - 业务主键是 output_url（不是 push_url）
 * - 实际推流地址 = output_url + "_" + channel（des 节点内拼接）
 * - channel 按 output_url 粘性分配，停再开同一路 push_url 不变
 * - 开流异步：HTTP 立即返回，建图在后台线程完成
 */

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../business/vp_centroid_track_node.h"
#include "../business/vp_event_sink_node.h"
#ifdef VP_WITH_MQTT
#include "../business/vp_geo_node.h"
#endif
#include "../draw/vp_box_draw_node.h"
#include "../inference/vp_yolo11_ort_node.h"
#include "../nodes/vp_rtmp_des_node.h"
#include "../nodes/vp_rtmp_src_node.h"
#include "../nodes/vp_rtsp_src_node.h"
#include "../nodes/vp_src_node.h"
#include "model_catalog.h"

namespace vp_services {

    /** 管线生命周期阶段（比单纯 running 布尔值更细） */
    enum class PipePhase {
        Idle = 0,     ///< 刚构造，尚未开流
        Starting,     ///< 后台线程正在加载模型 / 建图
        Running,      ///< 源已 start，正常跑帧
        Error,        ///< 开流失败，见 last_error()
        Stopped       ///< 已主动停止
    };

    /**
     * 单路管线：持有节点图与健康统计。
     * 线程约定：start_async 在独立线程建图；switch_model / stop 与建图互斥（graph_mutex_）。
     */
    class StreamPipeline {
    public:
        struct Options {
            std::string input_url;       ///< 拉流地址（rtsp/rtmp）
            std::string output_url;      ///< 业务主键；也是推流基址
            std::string task_id;         ///< 事件落盘目录名等
            std::string model_path = "./models/models_vehicle.onnx";
            std::string model_id;        ///< 目录内 id，如 aqm / bus；可空
            std::string decoder;         ///< 空则节点默认
            std::string encoder;
            std::string device_sn;
            std::string image_url_prefix;
            int bitrate = 4000;
            int channel = -1;            ///< <0 由 Registry 粘性分配
            int gpu_id = 0;
            float conf = 0.25f;
            float nms = 0.45f;
            std::vector<std::string> class_names;  ///< UTF-8 中文类别（可从 .names 注入）
        };

        explicit StreamPipeline(Options options);
        ~StreamPipeline();

        StreamPipeline(const StreamPipeline&) = delete;
        StreamPipeline& operator=(const StreamPipeline&) = delete;

        /** 异步建图开流，调用后立即返回；进度看 phase()/health() */
        void start_async();
        void stop();
        bool running() const;
        PipePhase phase() const { return phase_.load(); }

        /**
         * 对外健康字符串：
         * starting / waiting / ok / stalled / error / stopped
         */
        std::string health() const;
        std::string last_error() const;
        float out_fps() const { return out_fps_.load(); }
        int latency_ms() const { return latency_ms_.load(); }
        int last_frame_index() const { return last_frame_index_.load(); }
        /** 距最近一帧推送的毫秒；尚无帧返回 -1 */
        int64_t last_frame_age_ms() const;

        /**
         * 控制台预览：拷贝最近一帧 JPEG（画框后缩放）。
         * @return false 表示尚无可用预览帧
         */
        bool copy_preview_jpeg(std::vector<uint8_t>& out) const;

        /** 同流热切模型（flag2）；会 reset 跟踪 ID */
        void switch_model(const std::string& model_key_or_path);
        /** 把 task_id / 跟踪开关等同步到 event_sink */
        void sync_event_sink_config();

        const Options& options() const { return options_; }
        /** 实际推流地址（含 _channel） */
        std::string actual_output_url() const;

        std::shared_ptr<vp_nodes::vp_yolo11_ort_node> infer() const { return infer_; }
        std::shared_ptr<vp_nodes::vp_centroid_track_node> track() const { return track_; }
        std::shared_ptr<vp_nodes::vp_event_sink_node> event_sink() const { return event_sink_; }
#ifdef VP_WITH_MQTT
        std::shared_ptr<vp_nodes::vp_geo_node> geo() const { return geo_; }
#endif

    private:
        void start_sync();                 ///< 同步建图（仅由 start_async 线程调用）
        void rewire_locked();              ///< 重挂 track 之后的可选节点（需持 graph_mutex_）
        void apply_model_info(const ModelInfo& info);
        void install_hooks_locked();       ///< 挂 des/src 钩子，刷新健康统计
        void teardown_nodes();

        Options options_;
        std::atomic<bool> running_{false};
        std::atomic<bool> stop_done_{false};  ///< stop() 幂等，避免析构再拆一次
        std::atomic<PipePhase> phase_{PipePhase::Idle};
        mutable std::mutex graph_mutex_;   ///< 保护节点指针与连线
        mutable std::mutex err_mutex_;
        std::string last_error_;
        std::thread start_thread_;

        // ---- 健康统计（des 钩子写入，HTTP 只读）----
        std::atomic<float> out_fps_{0.f};
        std::atomic<int> latency_ms_{0};
        std::atomic<int> last_frame_index_{-1};
        std::atomic<int64_t> last_push_ms_{0};   ///< steady_clock 纪元毫秒
        std::atomic<int64_t> start_ms_{0};

        // ---- 控制台预览（draw 出帧钩子写入）----
        mutable std::mutex preview_mutex_;
        std::vector<uint8_t> preview_jpeg_;
        std::atomic<int64_t> last_preview_ms_{0};

        std::shared_ptr<vp_nodes::vp_src_node> src_;
        std::shared_ptr<vp_nodes::vp_yolo11_ort_node> infer_;
        std::shared_ptr<vp_nodes::vp_centroid_track_node> track_;
#ifdef VP_WITH_MQTT
        std::shared_ptr<vp_nodes::vp_geo_node> geo_;
#endif
        std::shared_ptr<vp_nodes::vp_box_draw_node> draw_;
        std::shared_ptr<vp_nodes::vp_event_sink_node> event_sink_;
        std::shared_ptr<vp_nodes::vp_rtmp_des_node> des_;
    };

    /** GET /streams 与控制面回包用的快照（值拷贝，无锁持有） */
    struct StreamStatus {
        std::string output_url;        ///< 业务键
        std::string push_url;          ///< 实际 RTMP 地址
        std::string input_url;
        std::string task_id;
        std::string model_id;
        std::string model_path;
        std::string health;
        std::string error;
        int channel = -1;
        int class_count = 0;
        float fps = 0.f;
        int latency_ms = 0;
        int64_t last_frame_age_ms = -1;
        bool running = false;
        bool track_enabled = false;
    };

    /**
     * 全局多路注册表（单例）。
     * - start：同 output_url 已 Starting/Running 则复用；Error/Stopped 可重建
     * - stop_all：进程退出前调用，避免 GStreamer/ORT 线程泄漏
     */
    class StreamRegistry {
    public:
        static StreamRegistry& instance();

        /** @param created 非空时写出是否新建（true）还是复用（false） */
        std::shared_ptr<StreamPipeline> start(StreamPipeline::Options options, bool* created = nullptr);
        bool stop(const std::string& output_url);
        void stop_all();
        std::shared_ptr<StreamPipeline> get(const std::string& output_url);
        std::vector<std::string> list() const;
        std::vector<StreamStatus> list_status() const;

    private:
        StreamRegistry() = default;
        /** 同 output_url 始终返回同一 channel；首次分配后写入 channel_by_url_ */
        int alloc_channel_locked(const std::string& output_url);

        mutable std::mutex mutex_;
        std::unordered_map<std::string, std::shared_ptr<StreamPipeline>> streams_;
        std::unordered_map<std::string, int> channel_by_url_;  ///< 停流后仍保留
        int next_channel_ = 0;
    };

}
