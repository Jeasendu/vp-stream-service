#pragma once

#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "../nodes/vp_node.h"
#include "../telemetry/mqtt_module.h"

namespace vp_nodes {

    /**
     * 地理投影节点（可选，需 VP_WITH_MQTT）：
     * 结合 MQTT 遥测位姿，把检测框像素投影为经纬度，写回 detection / 供事件 JSON。
     * HTTP：flag11 配 MQTT，flag12 开/关与参数。
     */

    // 像素→地理坐标参数（HTTP flag12）。
    struct vp_geo_config {
        bool enabled = false;
        double base_hfov = 84.0;          // 未变焦时水平视场角(度)
        double target_alt = 0.0;          // 目标海拔(米)，参与投影
        double max_pose_age_ms = 4000.0;  // 遥测过期阈值
        // 取框上哪个像素做投影：top_left | center | bottom_center
        std::string pixel_anchor = "top_left";
    };

    // 单目标投影结果
    struct vp_geo_target_result {
        int track_id = -1;
        int class_id = -1;
        std::string label;
        float score = 0.f;
        int x = 0;
        int y = 0;
        int width = 0;
        int height = 0;
        double pixel_u = 0.0;  // 投影用像素坐标
        double pixel_v = 0.0;
        bool valid = false;
        double latitude = 0.0;
        double longitude = 0.0;
    };

    // 整帧投影快照（供 HTTP 查询 / MQTT 回调）
    struct vp_geo_frame_result {
        std::string status = "no_frame";  // ok | error | no_frame | disabled
        std::string error;
        std::string output_url;
        std::string device_sn;
        int channel_index = -1;
        int frame_index = -1;
        double timestamp_ms = 0.0;
        double base_hfov = 0.0;
        double dynamic_hfov = 0.0;      // 按变焦修正后的 HFOV
        double absolute_alt = 0.0;      // 飞机海拔
        double ground_alt = 0.0;        // 激光地面海拔
        double effective_height = 0.0;  // absolute - ground，投影用相对高
        double drone_lat = 0.0;
        double drone_lon = 0.0;
        double gimbal_pitch = 0.0;
        double gimbal_roll = 0.0;
        double gimbal_yaw = 0.0;
        double zoom = 1.0;
        std::vector<vp_geo_target_result> results;
    };

    // MQTT 遥测对齐 + 像素→经纬度。
    // 输入: detections；按帧时间插值姿态，投影后写 geo_valid/lat/lon，并更新 snapshot
    class vp_geo_node final : public vp_node {
    public:
        using ResultCallback = std::function<void(const vp_geo_frame_result&)>;

        vp_geo_node(const std::string& node_name,
                    const std::string& output_url,
                    const std::string& device_sn,
                    mqtt_module::MQTTClient& mqtt);
        vp_geo_node(const std::string& node_name,
                    const std::string& output_url,
                    const std::string& device_sn,
                    mqtt_module::MQTTClient& mqtt,
                    ResultCallback callback,
                    vp_geo_config config);
        ~vp_geo_node() override;

        void set_enabled(bool enabled);
        bool enabled() const;
        void configure(vp_geo_config config);
        vp_geo_config config() const;
        void set_device_sn(const std::string& device_sn);
        const std::string& device_sn() const;
        const std::string& output_url() const { return output_url_; }
        vp_geo_frame_result snapshot() const;

    protected:
        std::shared_ptr<vp_objects::vp_meta> handle_frame_meta(
            std::shared_ptr<vp_objects::vp_frame_meta> meta) override;

    private:
        vp_geo_frame_result project(const vp_objects::vp_frame_meta& meta,
                                    const vp_geo_config& settings) const;
        static double now_ms();

        std::string output_url_;
        std::string device_sn_;
        mqtt_module::MQTTClient& mqtt_;
        ResultCallback callback_;
        mutable std::mutex mutex_;
        vp_geo_config config_;
        vp_geo_frame_result latest_;
    };

}
