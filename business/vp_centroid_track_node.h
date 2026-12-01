#pragma once

#include <mutex>
#include <unordered_map>

#include <opencv2/core.hpp>

#include "../nodes/vp_node.h"

namespace vp_nodes {
    /**
     * 质心最近邻跟踪（flag7 可开关；切模型时 reset）。
     *
     * 输入：meta->detections
     * 输出：为每条 detection 填 track_id
     * 规则：同 class_id 且质心距离 < max_match_dist → 同一目标；
     *       连续 max_miss 帧未匹配则删除轨迹。
     */
    class vp_centroid_track_node final : public vp_node {
    public:
        explicit vp_centroid_track_node(const std::string& node_name,
                                        float max_match_dist = 100.f,
                                        int max_miss = 10,
                                        size_t history_len = 20);
        ~vp_centroid_track_node() override;

        void set_enabled(bool enabled);
        bool enabled() const;
        /** 清空轨迹，next_id 从 1 起（热切模型后应调用） */
        void reset();

    protected:
        std::shared_ptr<vp_objects::vp_meta> handle_frame_meta(
            std::shared_ptr<vp_objects::vp_frame_meta> meta) override;

    private:
        struct TrackInfo {
            cv::Point2f prev{0.f, 0.f};  ///< 上一帧中心
            cv::Point2f last{0.f, 0.f};  ///< 当前中心
            int class_id = -1;           ///< 只与同类检测匹配
            int age = 0;                 ///< 存活帧数
            int missed = 0;              ///< 连续未匹配帧数
        };

        mutable std::mutex mutex_;
        bool enabled_ = true;
        float max_match_dist_ = 100.f;   ///< 匹配半径（像素）
        int max_miss_ = 10;              ///< 丢检容忍帧数
        size_t history_len_ = 20;        ///< 保留字段；轨迹点历史由下游自行维护
        int next_id_ = 1;
        std::unordered_map<int, TrackInfo> tracks_;
    };
}
