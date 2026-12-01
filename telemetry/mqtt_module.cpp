/**
 * mqtt_module.cpp
 * ------------------
 * MQTT 模块实现文件
 * 
 * 依赖: mosquitto, jsoncpp
 * 安装: sudo apt-get install libmosquittopp-dev libmosquitto-dev libjsoncpp-dev
 * 编译时链接: -lmosquittopp -lmosquitto -ljsoncpp
 */

#include "mqtt_module.h"
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cstring>
#include <regex>
#include <json/json.h>

// Mosquitto C++ 头文件
#include <mosquittopp.h>

namespace mqtt_module {

// ==========================================
// KalmanTimeSync 实现
// ==========================================

KalmanTimeSync::KalmanTimeSync(double process_noise, double measure_noise)
    : Q_(process_noise), R_(measure_noise) {}

double KalmanTimeSync::update(double measurement) {
    if (!is_initialized_) {
        offset_ = measurement;
        is_initialized_ = true;
        return offset_;
    }
    
    // 预测步骤
    double offset_pred = offset_;
    double P_pred = P_ + Q_;
    
    // 更新步骤
    double K = P_pred / (P_pred + R_);
    offset_ = offset_pred + K * (measurement - offset_pred);
    P_ = (1 - K) * P_pred;
    
    return offset_;
}

// ==========================================
// TimeSyncedTelemetryBuffer 实现
// ==========================================

TimeSyncedTelemetryBuffer::TimeSyncedTelemetryBuffer(int max_age_seconds, int max_gap_tolerance_ms)
    : max_age_ms_(max_age_seconds * 1000.0)
    , max_gap_tolerance_ms_(max_gap_tolerance_ms)
    , time_kalman_(1e-4, 100.0) {}

void TimeSyncedTelemetryBuffer::add(double drone_timestamp_ms, const PoseData& data, double server_recv_time_ms) {
    if (server_recv_time_ms == 0) {
        auto now = std::chrono::system_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch());
        server_recv_time_ms = static_cast<double>(ms.count());
    }
    
    std::lock_guard<std::mutex> lock(lock_);
    
    // 更新卡尔曼滤波器
    double raw_offset = server_recv_time_ms - drone_timestamp_ms;
    time_kalman_.update(raw_offset);
    
    // 二分插入保持有序
    auto it = std::lower_bound(timestamps_.begin(), timestamps_.end(), drone_timestamp_ms);
    auto idx = std::distance(timestamps_.begin(), it);
    timestamps_.insert(it, drone_timestamp_ms);
    datas_.insert(datas_.begin() + idx, data);
    
    // 清理过期数据
    double cutoff = drone_timestamp_ms - max_age_ms_;
    while (!timestamps_.empty() && timestamps_.front() < cutoff) {
        timestamps_.pop_front();
        datas_.pop_front();
    }
}

PoseData TimeSyncedTelemetryBuffer::getAlignedData(double video_capture_ts_server) {
    std::lock_guard<std::mutex> lock(lock_);
    
    if (timestamps_.empty()) {
        PoseData empty;
        empty.valid = false;
        return empty;
    }
    
    double current_offset = time_kalman_.getSmoothedOffset();
    double target_drone_ts = video_capture_ts_server - current_offset;
    
    return interpolate(target_drone_ts);
}

void TimeSyncedTelemetryBuffer::clear() {
    std::lock_guard<std::mutex> lock(lock_);
    timestamps_.clear();
    datas_.clear();
}

size_t TimeSyncedTelemetryBuffer::size() const {
    std::lock_guard<std::mutex> lock(lock_);
    return timestamps_.size();
}

bool TimeSyncedTelemetryBuffer::empty() const {
    std::lock_guard<std::mutex> lock(lock_);
    return timestamps_.empty();
}

PoseData TimeSyncedTelemetryBuffer::interpolate(double query_ts) {
    auto it = std::upper_bound(timestamps_.begin(), timestamps_.end(), query_ts);
    size_t idx = std::distance(timestamps_.begin(), it);
    
    if (idx >= timestamps_.size()) {
        auto result = datas_.back();
        result.valid = std::abs(query_ts - timestamps_.back()) <= max_gap_tolerance_ms_;
        return result;
    }
    
    if (idx == 0) {
        auto result = datas_.front();
        result.valid = std::abs(query_ts - timestamps_.front()) <= max_gap_tolerance_ms_;
        return result;
    }
    
    double t0 = timestamps_[idx - 1];
    double t1 = timestamps_[idx];
    const PoseData& d0 = datas_[idx - 1];
    const PoseData& d1 = datas_[idx];
    
    // 检查时间间隙是否过大
    if ((t1 - t0) > max_gap_tolerance_ms_) {
        if (std::abs(query_ts - t0) < std::abs(query_ts - t1)) {
            auto result = d0;
            result.valid = std::abs(query_ts - t0) <= max_gap_tolerance_ms_;
            return result;
        } else {
            auto result = d1;
            result.valid = std::abs(query_ts - t1) <= max_gap_tolerance_ms_;
            return result;
        }
    }
    
    if (t1 == t0) {
        auto result = d0;
        result.valid = true;
        return result;
    }
    
    double alpha = (query_ts - t0) / (t1 - t0);
    return mathInterpolate(d0, d1, alpha, query_ts);
}

PoseData TimeSyncedTelemetryBuffer::mathInterpolate(const PoseData& d0, const PoseData& d1, double alpha, double ts) {
    PoseData result;
    result.timestamp = ts;
    result.valid = true;
    
    // 线性插值
    result.latitude = d0.latitude + (d1.latitude - d0.latitude) * alpha;
    result.longitude = d0.longitude + (d1.longitude - d0.longitude) * alpha;
    result.altitude = d0.altitude + (d1.altitude - d0.altitude) * alpha;
    result.elevation = d0.elevation + (d1.elevation - d0.elevation) * alpha;
    // Laser validity is discrete. Use the sample closest to the requested frame.
    const PoseData& laser_sample = alpha < 0.5 ? d0 : d1;
    result.laser_target_altitude = laser_sample.laser_target_altitude;
    result.laser_target_distance = laser_sample.laser_target_distance;
    result.laser_target_error_state = laser_sample.laser_target_error_state;
    result.laser_target_valid = laser_sample.laser_target_valid;
    result.battery = d0.battery;
    result.zoom_factor = d1.zoom_factor;  // 使用最新的变焦值
    result.drone_pitch = d0.drone_pitch + (d1.drone_pitch - d0.drone_pitch) * alpha;
    result.drone_roll = d0.drone_roll + (d1.drone_roll - d0.drone_roll) * alpha;
    
    // 处理 heading 的 0-360 突变
    double heading0 = d0.heading;
    double heading1 = d1.heading;
    double diff = heading1 - heading0;
    if (diff > 180) heading1 -= 360;
    else if (diff < -180) heading1 += 360;
    result.heading = heading0 + (heading1 - heading0) * alpha;
    if (result.heading < 0) result.heading += 360;
    if (result.heading >= 360) result.heading -= 360;
    
    // SLERP 插值云台姿态
    auto q0 = eulerToQuaternion(d0.gimbal_yaw, d0.gimbal_pitch, d0.gimbal_roll);
    auto q1 = eulerToQuaternion(d1.gimbal_yaw, d1.gimbal_pitch, d1.gimbal_roll);
    auto q_interp = slerp(q0, q1, alpha);
    auto euler = quaternionToEuler(q_interp);
    result.gimbal_roll = euler[0];
    result.gimbal_pitch = euler[1];
    result.gimbal_yaw = euler[2];
    
    return result;
}

std::array<double, 4> TimeSyncedTelemetryBuffer::eulerToQuaternion(double yaw_deg, double pitch_deg, double roll_deg) {
    double y = yaw_deg * M_PI / 180.0 * 0.5;
    double p = pitch_deg * M_PI / 180.0 * 0.5;
    double r = roll_deg * M_PI / 180.0 * 0.5;
    
    double cy = std::cos(y), sy = std::sin(y);
    double cp = std::cos(p), sp = std::sin(p);
    double cr = std::cos(r), sr = std::sin(r);
    
    double w = cr * cp * cy + sr * sp * sy;
    double x = sr * cp * cy - cr * sp * sy;
    double yq = cr * sp * cy + sr * cp * sy;
    double z = cr * cp * sy - sr * sp * cy;
    
    return {w, x, yq, z};
}

std::array<double, 3> TimeSyncedTelemetryBuffer::quaternionToEuler(const std::array<double, 4>& q) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    
    double sinr_cosp = 2 * (w * x + y * z);
    double cosr_cosp = 1 - 2 * (x * x + y * y);
    double roll = std::atan2(sinr_cosp, cosr_cosp);
    
    double sinp = 2 * (w * y - z * x);
    double pitch;
    if (std::abs(sinp) >= 1)
        pitch = std::copysign(M_PI / 2, sinp);
    else
        pitch = std::asin(sinp);
    
    double siny_cosp = 2 * (w * z + x * y);
    double cosy_cosp = 1 - 2 * (y * y + z * z);
    double yaw = std::atan2(siny_cosp, cosy_cosp);
    
    return {roll * 180.0 / M_PI, pitch * 180.0 / M_PI, yaw * 180.0 / M_PI};
}

std::array<double, 4> TimeSyncedTelemetryBuffer::slerp(const std::array<double, 4>& q0, const std::array<double, 4>& q1, double t) {
    double dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
    
    std::array<double, 4> q1_adj = q1;
    if (dot < 0.0) {
        for (int i = 0; i < 4; ++i) q1_adj[i] = -q1[i];
        dot = -dot;
    }
    
    if (dot > 0.9995) {
        std::array<double, 4> result;
        for (int i = 0; i < 4; ++i)
            result[i] = q0[i] + t * (q1_adj[i] - q0[i]);
        double norm = std::sqrt(result[0]*result[0] + result[1]*result[1] + result[2]*result[2] + result[3]*result[3]);
        for (int i = 0; i < 4; ++i) result[i] /= norm;
        return result;
    }
    
    double theta_0 = std::acos(dot);
    double theta = theta_0 * t;
    double sin_theta = std::sin(theta);
    double sin_theta_0 = std::sin(theta_0);
    
    double s0 = std::cos(theta) - dot * sin_theta / sin_theta_0;
    double s1 = sin_theta / sin_theta_0;
    
    std::array<double, 4> result;
    for (int i = 0; i < 4; ++i)
        result[i] = s0 * q0[i] + s1 * q1_adj[i];
    return result;
}

// ==========================================
// MQTTClient 实现 - 使用 Mosquitto
// ==========================================

// 内部 Mosquitto 客户端类
class MosquittoClient : public mosqpp::mosquittopp {
public:
    MosquittoClient(const char* id, MQTTClient* parent)
        : mosqpp::mosquittopp(id), parent_(parent) {}
    
    void on_connect(int rc) override {
        if (parent_) parent_->onConnect(rc);
    }
    
    void on_disconnect(int rc) override {
        if (parent_) parent_->onDisconnect(rc);
    }
    
    void on_message(const struct mosquitto_message* msg) override {
        if (parent_ && msg && msg->payload) {
            std::string topic(msg->topic);
            std::string payload(static_cast<char*>(msg->payload), msg->payloadlen);
            parent_->onMessage(topic, payload);
        }
    }
    
private:
    MQTTClient* parent_;
};

namespace {

std::shared_ptr<TimeSyncedTelemetryBuffer> makeTelemetryBuffer(int history_seconds, int gap_tolerance_ms) {
    return std::make_shared<TimeSyncedTelemetryBuffer>(history_seconds, gap_tolerance_ms);
}

std::string extractDeviceSnFromTopic(const std::string& topic) {
    static const std::regex kTopicPattern(R"((?:thing|sys)/product/([^/]+)/)");
    std::smatch match;
    if (std::regex_search(topic, match, kTopicPattern) && match.size() >= 2) {
        return match[1].str();
    }
    return "";
}

} // namespace

MQTTClient::MQTTClient() {
    // 初始化 mosquitto 库
    mosqpp::lib_init();
}

MQTTClient::~MQTTClient() {
    disconnect();
    mosqpp::lib_cleanup();
}

void MQTTClient::setConfig(const MQTTConfig& config) {
    std::lock_guard<std::mutex> lock(config_mutex_);
    config_ = config;
    current_sn_ = config.target_device_sn;
    current_gateway_sn_ = config.target_gateway_sn;
    buffer_history_seconds_.store(config.buffer_history_seconds);
    max_gap_tolerance_ms_.store(config.max_gap_tolerance_ms);
}

MQTTConfig MQTTClient::getConfig() const {
    std::lock_guard<std::mutex> lock(config_mutex_);
    return config_;
}

bool MQTTClient::connect() {
    std::lock_guard<std::recursive_mutex> lifecycle(lifecycle_mutex_);
    disconnect();
    const auto config = getConfig();
    auto* client = new MosquittoClient(nullptr, this);
    {
        std::lock_guard<std::mutex> lock(config_mutex_);
        mqtt_client_ = client;
        subscribed_device_sns_.clear();
    }
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        device_states_.clear();
        device_debug_snapshots_.clear();
    }
    should_stop_ = false;
    if (!config.username.empty())
        client->username_pw_set(config.username.c_str(), config.password.c_str());
    client->reconnect_delay_set(1, 10, true);
    int rc = client->connect_async(config.host.c_str(), config.port, config.keepalive);
    if (rc == MOSQ_ERR_SUCCESS) rc = client->loop_start();
    if (rc != MOSQ_ERR_SUCCESS) {
        disconnect();
        return false;
    }
    for (int i = 0; i < 100 && !is_connected_; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (is_connected_) return true;
    disconnect();
    return false;
}

void MQTTClient::disconnect() {
    std::lock_guard<std::recursive_mutex> lifecycle(lifecycle_mutex_);
    should_stop_ = true;
    MosquittoClient* client = nullptr;
    {
        std::lock_guard<std::mutex> lock(config_mutex_);
        client = static_cast<MosquittoClient*>(mqtt_client_);
        mqtt_client_ = nullptr;
        subscribed_device_sns_.clear();
    }
    if (client) {
        client->disconnect();
        client->loop_stop(true);
        delete client;
    }
    is_connected_ = false;
}

bool MQTTClient::switchDevice(const std::string& new_sn) {
    std::lock_guard<std::mutex> lock(config_mutex_);

    try {
        const std::string old_sn = current_sn_;
        current_sn_ = new_sn;
        config_.target_device_sn = new_sn;

        if (is_connected_ && !new_sn.empty()) {
            std::cout << "[MQTT] 订阅新设备: " << new_sn << std::endl;
            subscribeTopicsLocked(new_sn);
        }

        if (is_connected_ && !old_sn.empty() && old_sn != new_sn) {
            auto it = stream_device_ref_counts_.find(old_sn);
            const bool still_needed_by_streams = (it != stream_device_ref_counts_.end() && it->second > 0);
            if (!still_needed_by_streams) {
                std::cout << "[MQTT] 退订旧设备: " << old_sn << std::endl;
                unsubscribeTopicsLocked(old_sn);
            }
        }

        return true;
    } catch (const std::exception& e) {
        std::cerr << "[MQTT] 切换设备失败: " << e.what() << std::endl;
        return false;
    }
}

std::string MQTTClient::getCurrentDeviceSN() const {
    std::lock_guard<std::mutex> lock(config_mutex_);
    return current_sn_;
}

std::string MQTTClient::getCurrentGatewaySN() const {
    std::lock_guard<std::mutex> lock(config_mutex_);
    return current_gateway_sn_;
}

void MQTTClient::setStatusCallback(StatusCallback callback) {
    status_callback_ = callback;
}

PoseData MQTTClient::getInterpolatedPose(double video_server_ts) {
    std::string device_sn;
    {
        std::lock_guard<std::mutex> lock(config_mutex_);
        device_sn = current_sn_;
    }
    return getInterpolatedPose(device_sn, video_server_ts);
}

PoseData MQTTClient::getInterpolatedPose(const std::string& device_sn, double video_server_ts) {
    std::shared_ptr<TimeSyncedTelemetryBuffer> history_buffer;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        auto it = device_states_.find(device_sn);
        if (it == device_states_.end() || !it->second.history_buffer) {
            PoseData empty;
            empty.valid = false;
            return empty;
        }
        history_buffer = it->second.history_buffer;
    }

    if (!history_buffer || history_buffer->empty()) {
        PoseData empty;
        empty.valid = false;
        return empty;
    }

    PoseData pose = history_buffer->getAlignedData(video_server_ts);
    if (pose.valid && pose.zoom_factor == 0) {
        pose.zoom_factor = 1.0;
    }
    return pose;
}

DroneStatus MQTTClient::getCurrentStatus() const {
    std::string device_sn;
    {
        std::lock_guard<std::mutex> lock(config_mutex_);
        device_sn = current_sn_;
    }
    return getCurrentStatus(device_sn);
}

DroneStatus MQTTClient::getCurrentStatus(const std::string& device_sn) const {
    std::lock_guard<std::mutex> lock(status_mutex_);
    auto it = device_states_.find(device_sn);
    if (it == device_states_.end()) {
        DroneStatus empty;
        empty.device_sn = device_sn;
        return empty;
    }
    auto status = it->second.status;
    const auto debug = device_debug_snapshots_.find(device_sn);
    const double now = std::chrono::duration<double, std::milli>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    status.is_online = is_connected_ && debug != device_debug_snapshots_.end() &&
        now - debug->second.osd_server_recv_ts <= max_gap_tolerance_ms_.load();
    return status;
}

MQTTDebugSnapshot MQTTClient::getDebugSnapshot(const std::string& device_sn) const {
    std::lock_guard<std::mutex> lock(status_mutex_);
    auto it = device_debug_snapshots_.find(device_sn);
    if (it == device_debug_snapshots_.end()) {
        MQTTDebugSnapshot empty;
        empty.device_sn = device_sn;
        return empty;
    }
    return it->second;
}

bool MQTTClient::checkDeviceOnline(const std::string& device_sn) {
    DroneStatus status = getCurrentStatus(device_sn);
    if (!status.is_online) {
        return false;
    }
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    return (ms - status.timestamp) <= 60000;  // 60秒内有心跳视为在线
}

void MQTTClient::ensureDeviceSubscribed(const std::string& device_sn) {
    if (device_sn.empty()) return;

    std::lock_guard<std::mutex> lock(config_mutex_);
    stream_device_ref_counts_[device_sn]++;
    if (is_connected_) {
        subscribeTopicsLocked(device_sn);
    }
}

void MQTTClient::releaseDeviceSubscription(const std::string& device_sn) {
    if (device_sn.empty()) return;

    std::lock_guard<std::mutex> lock(config_mutex_);
    auto it = stream_device_ref_counts_.find(device_sn);
    if (it == stream_device_ref_counts_.end()) {
        return;
    }

    if (it->second > 1) {
        --it->second;
        return;
    }

    stream_device_ref_counts_.erase(it);
    if (is_connected_ && device_sn != current_sn_) {
        unsubscribeTopicsLocked(device_sn);
    }
}

MQTTClient::DeviceTelemetryState& MQTTClient::getOrCreateDeviceStateLocked(const std::string& device_sn) {
    auto& state = device_states_[device_sn];
    if (state.status.device_sn.empty()) {
        state.status.device_sn = device_sn;
    }
    if (!state.history_buffer) {
        state.history_buffer = makeTelemetryBuffer(
            buffer_history_seconds_.load(),
            max_gap_tolerance_ms_.load());
    }
    return state;
}

void MQTTClient::onConnect(int rc) {
    std::lock_guard<std::mutex> lock(config_mutex_);
    if (rc != 0 || !mqtt_client_ || should_stop_) {
        is_connected_ = false;
        return;
    }
    subscribed_device_sns_.clear();
    if (!current_sn_.empty()) subscribeTopicsLocked(current_sn_);
    for (const auto& item : stream_device_ref_counts_)
        if (item.second > 0) subscribeTopicsLocked(item.first);
    is_connected_ = true;
}

void MQTTClient::onDisconnect(int rc) {
    is_connected_ = false;
    std::lock_guard<std::mutex> lock(config_mutex_);
    subscribed_device_sns_.clear();
}

void MQTTClient::onMessage(const std::string& topic, const std::string& payload) {
    try {
        std::string device_sn = extractDeviceSnFromTopic(topic);
        if (device_sn.empty()) {
            std::lock_guard<std::mutex> lock(config_mutex_);
            device_sn = current_sn_;
        }

        if (device_sn.empty()) {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(status_mutex_);
            getOrCreateDeviceStateLocked(device_sn);
        }

        auto now = std::chrono::system_clock::now();
        double server_recv_ts = std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()).count();

        {
            std::lock_guard<std::mutex> lock(status_mutex_);
            auto& snapshot = device_debug_snapshots_[device_sn];
            snapshot.device_sn = device_sn;
            if (topic.find("osd") != std::string::npos) {
                snapshot.osd_topic = topic;
                snapshot.osd_payload = payload;
                snapshot.osd_server_recv_ts = server_recv_ts;
            } else if (topic.find("status") != std::string::npos) {
                snapshot.status_topic = topic;
                snapshot.status_payload = payload;
                snapshot.status_server_recv_ts = server_recv_ts;
            } else if (topic.find("state") != std::string::npos) {
                snapshot.state_topic = topic;
                snapshot.state_payload = payload;
                snapshot.state_server_recv_ts = server_recv_ts;
            }
        }

        if (topic.find("osd") != std::string::npos) {
            handleOsdMessage(device_sn, payload, server_recv_ts);
        } else if (topic.find("status") != std::string::npos) {
            handleStatusMessage(device_sn, payload, server_recv_ts);
        } else if (topic.find("state") != std::string::npos) {
            handleStateMessage(device_sn, payload, server_recv_ts);
        }
    } catch (const std::exception& e) {
        std::cerr << "[MQTT] 处理消息失败: " << e.what() << std::endl;
    }
}

void MQTTClient::subscribeTopicsLocked(const std::string& device_sn) {
    if (device_sn.empty() || !mqtt_client_ || subscribed_device_sns_.count(device_sn) > 0) return;

    try {
        auto* client = static_cast<MosquittoClient*>(mqtt_client_);
        std::vector<std::string> topics = {
            "thing/product/" + device_sn + "/osd",
            "sys/product/" + device_sn + "/status",
            "thing/product/" + device_sn + "/state"
        };

        for (const auto& topic : topics) {
            int rc = client->subscribe(nullptr, topic.c_str(), 0);
            if (rc == MOSQ_ERR_SUCCESS) {
                std::cout << "[MQTT] 已订阅: " << topic << std::endl;
            } else {
                std::cerr << "[MQTT] 订阅失败: " << topic << ", 错误码: " << rc << std::endl;
            }
        }

        subscribed_device_sns_.insert(device_sn);
    } catch (const std::exception& e) {
        std::cerr << "[MQTT] 订阅失败: " << e.what() << std::endl;
    }
}

void MQTTClient::unsubscribeTopicsLocked(const std::string& device_sn) {
    if (device_sn.empty() || !mqtt_client_ || subscribed_device_sns_.count(device_sn) == 0) return;

    try {
        auto* client = static_cast<MosquittoClient*>(mqtt_client_);
        std::vector<std::string> topics = {
            "thing/product/" + device_sn + "/osd",
            "sys/product/" + device_sn + "/status",
            "thing/product/" + device_sn + "/state"
        };

        for (const auto& topic : topics) {
            client->unsubscribe(nullptr, topic.c_str());
            std::cout << "[MQTT] 已退订: " << topic << std::endl;
        }

        subscribed_device_sns_.erase(device_sn);
    } catch (const std::exception& e) {
        std::cerr << "[MQTT] 退订失败: " << e.what() << std::endl;
    }
}

void MQTTClient::handleOsdMessage(const std::string& device_sn, const std::string& payload, double server_recv_ts) {
    try {
        Json::Value root;
        Json::Reader reader;
        if (!reader.parse(payload, root)) {
            std::cerr << "[MQTT] JSON解析失败" << std::endl;
            return;
        }

        // 兼容不同层级
        Json::Value data = root.isMember("data") ? root["data"] : root;

        // gateway 是机场 SN，可用于过滤串台消息。
        std::string message_gateway;
        if (root.isMember("gateway") && root["gateway"].isString()) {
            message_gateway = root["gateway"].asString();
        } else if (data.isMember("gateway") && data["gateway"].isString()) {
            message_gateway = data["gateway"].asString();
        }

        std::string target_gateway;
        {
            std::lock_guard<std::mutex> lock(config_mutex_);
            target_gateway = current_gateway_sn_;
        }
        if (!target_gateway.empty() && !message_gateway.empty() && message_gateway != target_gateway) {
            return;
        }

        // 提取无人机原始时间戳
        double drone_origin_ts = data.isMember("timestamp") ? data["timestamp"].asDouble() 
                                : (root.isMember("timestamp") ? root["timestamp"].asDouble() : server_recv_ts);
        
        // 1. 解析基础姿态
        if (!data.isObject() || !data.isMember("latitude") || !data.isMember("longitude") ||
            !data["latitude"].isNumeric() || !data["longitude"].isNumeric()) return;
        if (!std::isfinite(drone_origin_ts) || drone_origin_ts <= 0) return;
        if (drone_origin_ts < 1e11) drone_origin_ts *= 1000.0;
        double lat = data.get("latitude", 0.0).asDouble();
        double lon = data.get("longitude", 0.0).asDouble();
        double alt = data.isMember("height") ? data["height"].asDouble() 
                   : data.get("altitude", 0.0).asDouble();
        double elevation = data.get("elevation", 0.0).asDouble();
        double heading = data.get("attitude_head", 0.0).asDouble();
        double drone_pitch = data.get("attitude_pitch", 0.0).asDouble();
        double drone_roll = data.get("attitude_roll", 0.0).asDouble();
        
        // 2. 动态寻找 Payload 数据包
        Json::Value payload_data;
        for (const auto& key : data.getMemberNames()) {
            if (data[key].isObject() && data[key].isMember("gimbal_pitch")) {
                payload_data = data[key];
                break;
            }
        }
        
        // 3. 解析云台数据
        double g_pitch = payload_data.get("gimbal_pitch", 0.0).asDouble();
        double g_roll = payload_data.get("gimbal_roll", 0.0).asDouble();
        double g_yaw = payload_data.get("gimbal_yaw", heading).asDouble();
        double laser_target_altitude = payload_data.get("measure_target_altitude", 0.0).asDouble();
        double laser_target_distance = payload_data.get("measure_target_distance", 0.0).asDouble();
        int laser_target_error_state = payload_data.get("measure_target_error_state", -1).asInt();
        bool laser_target_valid =
            laser_target_error_state == 0 &&
            std::isfinite(laser_target_altitude) &&
            std::isfinite(laser_target_distance) &&
            laser_target_distance > 0.0 &&
            alt > laser_target_altitude;
        
        // 4. 解析相机变焦信息
        double zoom_factor = payload_data.get("zoom_factor", 1.0).asDouble();
        if (zoom_factor == 1.0 && data.isMember("cameras")) {
            const auto& cameras = data["cameras"];
            if (cameras.isArray()) {
                for (const auto& cam : cameras) {
                    double zf = cam.get("zoom_factor", 1.0).asDouble();
                    if (zf > 1.0) {
                        zoom_factor = zf;
                        break;
                    }
                }
            }
        }
        if (zoom_factor < 0.1) zoom_factor = 1.0;

        std::shared_ptr<TimeSyncedTelemetryBuffer> history_buffer;
        int battery_level = 0;
        {
            std::lock_guard<std::mutex> lock(status_mutex_);
            auto& device_state = getOrCreateDeviceStateLocked(device_sn);
            auto& current_status = device_state.status;
            current_status.device_sn = device_sn;
            current_status.coordinates.latitude = lat;
            current_status.coordinates.longitude = lon;
            current_status.coordinates.altitude = alt;
            current_status.coordinates.elevation = elevation;
            current_status.coordinates.laser_target_altitude = laser_target_altitude;
            current_status.coordinates.laser_target_distance = laser_target_distance;
            current_status.coordinates.laser_target_error_state = laser_target_error_state;
            current_status.coordinates.laser_target_valid = laser_target_valid;
            current_status.coordinates.heading = heading;
            current_status.coordinates.pitch = drone_pitch;
            current_status.coordinates.roll = drone_roll;
            current_status.coordinates.timestamp = drone_origin_ts;

            current_status.gimbal_attitude.pitch = g_pitch;
            current_status.gimbal_attitude.roll = g_roll;
            current_status.gimbal_attitude.yaw = g_yaw;
            current_status.gimbal_attitude.timestamp = drone_origin_ts;

            current_status.is_online = true;
            current_status.timestamp = drone_origin_ts;
            current_status.zoom_factor = zoom_factor;

            if (data.isMember("battery")) {
                const auto& bat = data["battery"];
                if (bat.isObject()) {
                    current_status.battery_level = bat.get("capacity_percent", 0).asInt();
                } else {
                    current_status.battery_level = bat.asInt();
                }
            }
            battery_level = current_status.battery_level;
            history_buffer = device_state.history_buffer;
        }

        PoseData buffer_data;
        buffer_data.latitude = lat;
        buffer_data.longitude = lon;
        buffer_data.altitude = alt;
        buffer_data.elevation = elevation;
        buffer_data.laser_target_altitude = laser_target_altitude;
        buffer_data.laser_target_distance = laser_target_distance;
        buffer_data.laser_target_error_state = laser_target_error_state;
        buffer_data.laser_target_valid = laser_target_valid;
        buffer_data.heading = heading;
        buffer_data.gimbal_pitch = g_pitch;
        buffer_data.gimbal_roll = g_roll;
        buffer_data.gimbal_yaw = g_yaw;
        buffer_data.drone_pitch = drone_pitch;
        buffer_data.drone_roll = drone_roll;
        buffer_data.battery = battery_level;
        buffer_data.zoom_factor = zoom_factor;
        buffer_data.timestamp = drone_origin_ts;
        buffer_data.valid = true;

        if (history_buffer) {
            history_buffer->add(drone_origin_ts, buffer_data, server_recv_ts);
        }

        triggerStatusCallback(device_sn);
    } catch (const std::exception& e) {
        std::cerr << "[MQTT] 处理OSD消息失败: " << e.what() << std::endl;
    }
}

void MQTTClient::handleStatusMessage(const std::string& device_sn, const std::string& payload, double server_recv_ts) {
    // 处理设备状态消息 (上下线等)
    // 可根据需要扩展
}

void MQTTClient::handleStateMessage(const std::string& device_sn, const std::string& payload, double server_recv_ts) {
    // 处理设备拓扑状态消息
    // 可根据需要扩展
}

void MQTTClient::triggerStatusCallback(const std::string& device_sn) {
    if (!status_callback_) {
        return;
    }

    std::string current_sn;
    {
        std::lock_guard<std::mutex> lock(config_mutex_);
        current_sn = current_sn_;
    }
    if (device_sn.empty() || device_sn != current_sn) {
        return;
    }

    try {
        DroneStatus current_status = getCurrentStatus(device_sn);
        status_callback_(current_status);
    } catch (const std::exception& e) {
        std::cerr << "[MQTT] 回调执行异常: " << e.what() << std::endl;
    }
}

// ==========================================
// GeoUtils 实现
// ==========================================

double GeoUtils::calculateDynamicHFOV(double base_hfov_deg, double zoom_factor) {
    if (zoom_factor <= 1.0) {
        return base_hfov_deg;
    }
    double base_rad = radians(base_hfov_deg);
    double curr_rad = 2 * std::atan(std::tan(base_rad / 2) / zoom_factor);
    return degrees(curr_rad);
}

std::vector<std::pair<double, double>> GeoUtils::pixelToWorldBatch(
    const std::vector<double>& u_arr,
    const std::vector<double>& v_arr,
    int img_w, int img_h,
    double hfov_deg,
    double drone_lat, double drone_lon, double drone_alt,
    double gimbal_pitch, double gimbal_roll, double gimbal_yaw,
    double target_alt,
    double min_depression_angle)
{
    std::vector<std::pair<double, double>> results;
    results.reserve(u_arr.size());
    
    if (u_arr.size() != v_arr.size()) return results;
    results.assign(u_arr.size(), {0.0, 0.0});
    if (u_arr.empty() || img_w <= 0 || img_h <= 0 ||
        !std::isfinite(hfov_deg) || hfov_deg <= 0 || hfov_deg >= 180 ||
        !std::isfinite(drone_lat) || std::abs(drone_lat) >= 89.9 ||
        !std::isfinite(drone_lon) || std::abs(drone_lon) > 180 ||
        !std::isfinite(drone_alt) || !std::isfinite(target_alt) || drone_alt <= target_alt ||
        !std::isfinite(gimbal_pitch) || !std::isfinite(gimbal_roll) || !std::isfinite(gimbal_yaw) ||
        !std::isfinite(min_depression_angle) || min_depression_angle < 0 || min_depression_angle >= 90)
        return results;
    results.clear();
    
    // 1. 计算焦距 (像素单位)
    double f_val = (img_w / 2.0) / std::tan(radians(hfov_deg / 2.0));
    
    // 2. 图像中心
    double cx = img_w / 2.0;
    double cy = img_h / 2.0;
    
    // 3. 构建旋转矩阵
    // Camera Frame (X右, Y下, Z前) -> Body Frame (X前, Y右, Z下)
    double R_cam2body[3][3] = {
        {0, 0, 1},
        {1, 0, 0},
        {0, 1, 0}
    };
    
    // Body Frame -> NED Frame
    double y_rad = radians(gimbal_yaw);
    double p_rad = radians(gimbal_pitch);
    double r_rad = radians(gimbal_roll);
    
    double cr = std::cos(r_rad), sr = std::sin(r_rad);
    double cp = std::cos(p_rad), sp = std::sin(p_rad);
    double cy_rot = std::cos(y_rad), sy_rot = std::sin(y_rad);
    
    // Rx (Roll)
    double Rx[3][3] = {{1, 0, 0}, {0, cr, -sr}, {0, sr, cr}};
    // Ry (Pitch)
    double Ry[3][3] = {{cp, 0, sp}, {0, 1, 0}, {-sp, 0, cp}};
    // Rz (Yaw)
    double Rz[3][3] = {{cy_rot, -sy_rot, 0}, {sy_rot, cy_rot, 0}, {0, 0, 1}};
    
    // R_body2ned = Rz @ Ry @ Rx
    double temp[3][3];
    double R_body2ned[3][3];
    
    // temp = Ry @ Rx
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            temp[i][j] = 0;
            for (int k = 0; k < 3; ++k) {
                temp[i][j] += Ry[i][k] * Rx[k][j];
            }
        }
    }
    
    // R_body2ned = Rz @ temp
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            R_body2ned[i][j] = 0;
            for (int k = 0; k < 3; ++k) {
                R_body2ned[i][j] += Rz[i][k] * temp[k][j];
            }
        }
    }
    
    // R_final = R_body2ned @ R_cam2body
    double R_final[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            R_final[i][j] = 0;
            for (int k = 0; k < 3; ++k) {
                R_final[i][j] += R_body2ned[i][k] * R_cam2body[k][j];
            }
        }
    }
    
    // 4. 批量处理每个点
    double delta_h = drone_alt - target_alt;
    
    for (size_t i = 0; i < u_arr.size(); ++i) {
        // 相机坐标系下的射线向量
        double vec_cam[3] = {u_arr[i] - cx, v_arr[i] - cy, f_val};
        
        // 旋转到NED坐标系
        double vec_ned[3] = {0, 0, 0};
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                vec_ned[row] += R_final[row][col] * vec_cam[col];
            }
        }
        
        double vx = vec_ned[0];  // North
        double vy = vec_ned[1];  // East
        double vz = vec_ned[2];  // Down
        
        // 检查射线是否向下
        const double horizontal = std::hypot(vx, vy);
        const double depression = std::atan2(vz, horizontal) * 180.0 / PI;
        if (!std::isfinite(u_arr[i]) || !std::isfinite(v_arr[i]) ||
            vz <= 1e-3 || depression < min_depression_angle) {
            results.push_back({0.0, 0.0});
            continue;
        }
        
        // 计算与地面的交点
        double t = delta_h / vz;
        if (t <= 0) {
            results.push_back({0.0, 0.0});
            continue;
        }
        
        double d_north = t * vx;
        double d_east = t * vy;
        
        // 米 -> 经纬度转换
        double d_lat_deg = degrees(d_north / R_EARTH);
        double d_lon_deg = degrees(d_east / (R_EARTH * std::cos(radians(drone_lat))));
        
        double result_lat = drone_lat + d_lat_deg;
        double result_lon = drone_lon + d_lon_deg;
        
        results.push_back({result_lat, result_lon});
    }
    
    return results;
}

std::pair<double, double> GeoUtils::pixelToWorld(
    double u, double v,
    int img_w, int img_h,
    double hfov_deg,
    double drone_lat, double drone_lon, double drone_alt,
    double gimbal_pitch, double gimbal_roll, double gimbal_yaw,
    double target_alt,
    double min_depression_angle)
{
    auto results = pixelToWorldBatch({u}, {v}, img_w, img_h, hfov_deg,
        drone_lat, drone_lon, drone_alt, gimbal_pitch, gimbal_roll, gimbal_yaw,
        target_alt, min_depression_angle);
    
    if (results.empty()) {
        return {0.0, 0.0};
    }
    return results[0];
}

// ==========================================
// 全局 MQTT 服务实例
// ==========================================

static std::unique_ptr<MQTTClient> g_mqtt_service;
static std::mutex g_mqtt_service_mutex;

MQTTClient& getMQTTService() {
    std::lock_guard<std::mutex> lock(g_mqtt_service_mutex);
    if (!g_mqtt_service) {
        g_mqtt_service = std::make_unique<MQTTClient>();
    }
    return *g_mqtt_service;
}

bool initMQTTService(const MQTTConfig& config) {
    std::lock_guard<std::mutex> lock(g_mqtt_service_mutex);
    if (!g_mqtt_service) {
        g_mqtt_service = std::make_unique<MQTTClient>();
    }
    g_mqtt_service->setConfig(config);
    return g_mqtt_service->connect();
}

void stopMQTTService() {
    std::lock_guard<std::mutex> lock(g_mqtt_service_mutex);
    if (g_mqtt_service) {
        g_mqtt_service->disconnect();
        g_mqtt_service.reset();
    }
}

} // namespace mqtt_module
