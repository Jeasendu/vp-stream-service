#include "vp_centroid_track_node.h"

#include <set>

namespace vp_nodes {

vp_centroid_track_node::vp_centroid_track_node(const std::string& node_name,
                                               float max_match_dist,
                                               int max_miss,
                                               size_t history_len)
    : vp_node(node_name),
      max_match_dist_(max_match_dist),
      max_miss_(max_miss),
      history_len_(history_len) {
    (void)history_len_;
    initialized();
}

vp_centroid_track_node::~vp_centroid_track_node() {
    deinitialized();
}

void vp_centroid_track_node::set_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    enabled_ = enabled;
}

bool vp_centroid_track_node::enabled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return enabled_;
}

void vp_centroid_track_node::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    tracks_.clear();
    next_id_ = 1;
}

std::shared_ptr<vp_objects::vp_meta> vp_centroid_track_node::handle_frame_meta(
    std::shared_ptr<vp_objects::vp_frame_meta> meta) {
    if (!meta) return meta;

    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_) {
        for (auto& det : meta->detections) det.track_id = -1;
        return meta;
    }

    // 先全部记 miss，匹配成功再清零
    for (auto& kv : tracks_) kv.second.missed++;

    const float max_d2 = max_match_dist_ * max_match_dist_;
    std::set<int> matched;
    std::unordered_map<int, TrackInfo> next;

    // 贪心最近邻：每帧每个检测只匹配一个同类别未占用轨迹
    for (auto& det : meta->detections) {
        const cv::Point2f c(det.x + det.width * 0.5f, det.y + det.height * 0.5f);
        int best_id = -1;
        float best_d2 = max_d2;
        for (auto& kv : tracks_) {
            if (matched.count(kv.first)) continue;
            if (kv.second.class_id != det.class_id) continue;
            const float dx = c.x - kv.second.last.x;
            const float dy = c.y - kv.second.last.y;
            const float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_id = kv.first;
            }
        }

        if (best_id >= 0) {
            auto tr = tracks_[best_id];
            tr.prev = tr.last;
            tr.last = c;
            tr.age++;
            tr.missed = 0;
            next[best_id] = tr;
            matched.insert(best_id);
            det.track_id = best_id;
        } else {
            // 无匹配 → 新轨迹
            TrackInfo tr;
            tr.prev = c;
            tr.last = c;
            tr.class_id = det.class_id;
            tr.age = 1;
            const int id = next_id_++;
            next[id] = tr;
            matched.insert(id);
            det.track_id = id;
        }
    }

    // 未匹配但未超 max_miss 的轨迹继续保留（短暂丢检）
    for (auto& kv : tracks_) {
        if (next.find(kv.first) == next.end() && kv.second.missed < max_miss_) {
            next[kv.first] = kv.second;
        }
    }
    tracks_.swap(next);
    return meta;
}

}
