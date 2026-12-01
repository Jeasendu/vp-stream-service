#include "vp_geo_node.h"

#include <cmath>
#include <stdexcept>

namespace vp_nodes {

double vp_geo_node::now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

vp_geo_node::vp_geo_node(const std::string& node_name,
                         const std::string& output_url,
                         const std::string& device_sn,
                         mqtt_module::MQTTClient& mqtt)
    : vp_geo_node(node_name, output_url, device_sn, mqtt, {}, vp_geo_config()) {}

vp_geo_node::vp_geo_node(const std::string& node_name,
                         const std::string& output_url,
                         const std::string& device_sn,
                         mqtt_module::MQTTClient& mqtt,
                         ResultCallback callback,
                         vp_geo_config config)
    : vp_node(node_name),
      output_url_(output_url),
      device_sn_(device_sn),
      mqtt_(mqtt),
      callback_(std::move(callback)),
      config_(std::move(config)) {
    if (device_sn_.empty()) {
        // 允许先建后绑 SN；未绑定时 project 会报错。
    } else {
        mqtt_.ensureDeviceSubscribed(device_sn_);
    }
    latest_.status = "no_frame";
    latest_.output_url = output_url_;
    latest_.device_sn = device_sn_;
    initialized();
}

vp_geo_node::~vp_geo_node() {
    deinitialized();
    if (!device_sn_.empty()) {
        mqtt_.releaseDeviceSubscription(device_sn_);
    }
}

void vp_geo_node::set_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.enabled = enabled;
}

bool vp_geo_node::enabled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.enabled;
}

void vp_geo_node::configure(vp_geo_config config) {
    if (!(config.base_hfov > 0.0 && config.base_hfov < 180.0) ||
        !(config.max_pose_age_ms > 0.0) ||
        (config.pixel_anchor != "top_left" && config.pixel_anchor != "center" &&
         config.pixel_anchor != "bottom_center")) {
        throw std::invalid_argument("invalid geo config");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = std::move(config);
}

vp_geo_config vp_geo_node::config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

void vp_geo_node::set_device_sn(const std::string& device_sn) {
    std::string old;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (device_sn_ == device_sn) return;
        old = device_sn_;
        device_sn_ = device_sn;
        latest_.device_sn = device_sn_;
    }
    if (!old.empty()) mqtt_.releaseDeviceSubscription(old);
    if (!device_sn.empty()) mqtt_.ensureDeviceSubscribed(device_sn);
}

const std::string& vp_geo_node::device_sn() const {
    return device_sn_;
}

vp_geo_frame_result vp_geo_node::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
}

std::shared_ptr<vp_objects::vp_meta> vp_geo_node::handle_frame_meta(
    std::shared_ptr<vp_objects::vp_frame_meta> meta) {
    if (!meta) return meta;

    const auto settings = config();
    if (!settings.enabled) {
        for (auto& det : meta->detections) {
            det.geo_valid = false;
            det.latitude = 0.0;
            det.longitude = 0.0;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        latest_.status = "disabled";
        latest_.results.clear();
        return meta;
    }

    try {
        auto value = project(*meta, settings);
        for (size_t i = 0; i < meta->detections.size() && i < value.results.size(); ++i) {
            meta->detections[i].geo_valid = value.results[i].valid;
            meta->detections[i].latitude = value.results[i].latitude;
            meta->detections[i].longitude = value.results[i].longitude;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            latest_ = value;
        }
        if (callback_) callback_(value);
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_.status = "error";
        latest_.error = e.what();
        latest_.results.clear();
    }
    return meta;
}

vp_geo_frame_result vp_geo_node::project(const vp_objects::vp_frame_meta& meta,
                                         const vp_geo_config& settings) const {
    const double frame_ts = std::chrono::duration<double, std::milli>(
        meta.create_time.time_since_epoch()).count();

    vp_geo_frame_result value;
    value.output_url = output_url_;
    value.device_sn = device_sn_;
    value.channel_index = meta.channel_index;
    value.frame_index = meta.frame_index;
    value.timestamp_ms = frame_ts;
    value.base_hfov = settings.base_hfov;

    if (device_sn_.empty()) {
        value.status = "error";
        value.error = "device_sn empty";
        return value;
    }

    // 按帧时间戳插值姿态；遥测过期/无激光相对高则整帧投影失败
    auto pose = mqtt_.getInterpolatedPose(device_sn_, frame_ts);
    const auto debug = mqtt_.getDebugSnapshot(device_sn_);
    std::string error;
    if (!mqtt_.isConnected()) error = "MQTT disconnected";
    else if (debug.osd_server_recv_ts <= 0 ||
             now_ms() - debug.osd_server_recv_ts > settings.max_pose_age_ms) {
        error = "Telemetry missing or stale";
    } else if (!pose.valid) {
        error = "No pose aligned with this frame";
    } else if (!std::isfinite(pose.latitude) || !std::isfinite(pose.longitude) ||
               std::abs(pose.latitude) >= 89.9 || std::abs(pose.longitude) > 180) {
        error = "Invalid drone coordinates";
    } else if (!pose.laser_target_valid || !std::isfinite(pose.altitude) ||
               !std::isfinite(pose.laser_target_altitude) ||
               pose.altitude <= pose.laser_target_altitude) {
        error = "Relative ground height unavailable: valid laser measurement required";
    }

    const double height = pose.altitude - pose.laser_target_altitude;
    // 变焦会缩小有效视场角
    const double hfov = mqtt_module::GeoUtils::calculateDynamicHFOV(
        settings.base_hfov, pose.zoom_factor);
    value.dynamic_hfov = hfov;
    value.absolute_alt = pose.altitude;
    value.ground_alt = pose.laser_target_altitude;
    value.effective_height = height;
    value.drone_lat = pose.latitude;
    value.drone_lon = pose.longitude;
    value.gimbal_pitch = pose.gimbal_pitch;
    value.gimbal_roll = pose.gimbal_roll;
    value.gimbal_yaw = pose.gimbal_yaw;
    value.zoom = pose.zoom_factor;
    value.status = error.empty() ? "ok" : "error";
    value.error = error;

    const int fw = meta.original_width > 0 ? meta.original_width
        : (meta.frame.empty() ? 0 : meta.frame.cols);
    const int fh = meta.original_height > 0 ? meta.original_height
        : (meta.frame.empty() ? 0 : meta.frame.rows);

    // 按 pixel_anchor 取投影像素（默认框左上角）
    std::vector<double> u, v;
    u.reserve(meta.detections.size());
    v.reserve(meta.detections.size());
    for (const auto& det : meta.detections) {
        double x = det.x;
        double y = det.y;
        if (settings.pixel_anchor == "center") {
            x += det.width * 0.5;
            y += det.height * 0.5;
        } else if (settings.pixel_anchor == "bottom_center") {
            x += det.width * 0.5;
            y += det.height;
        }
        u.push_back(x);
        v.push_back(y);
    }

    std::vector<std::pair<double, double>> gps(meta.detections.size(), {0.0, 0.0});
    if (error.empty() && fw > 0 && fh > 0) {
        // 批量：像素 → 云台姿态 → 地面经纬度
        gps = mqtt_module::GeoUtils::pixelToWorldBatch(
            u, v, fw, fh, hfov, pose.latitude, pose.longitude, height,
            pose.gimbal_pitch, pose.gimbal_roll, pose.gimbal_yaw,
            settings.target_alt, 5.0);
    }

    value.results.reserve(meta.detections.size());
    for (size_t i = 0; i < meta.detections.size(); ++i) {
        const auto& det = meta.detections[i];
        const auto& point = gps[i];
        vp_geo_target_result row;
        row.track_id = det.track_id;
        row.class_id = det.class_id;
        row.label = det.label;
        row.score = det.score;
        row.x = det.x;
        row.y = det.y;
        row.width = det.width;
        row.height = det.height;
        row.pixel_u = u[i];
        row.pixel_v = v[i];
        row.valid = error.empty() && std::isfinite(point.first) && std::isfinite(point.second) &&
                    (point.first != 0.0 || point.second != 0.0);
        row.latitude = row.valid ? point.first : 0.0;
        row.longitude = row.valid ? point.second : 0.0;
        value.results.push_back(row);
    }
    return value;
}

}
