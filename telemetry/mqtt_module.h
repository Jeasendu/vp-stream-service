/**
 * mqtt_module.h
 * ------------------
 * MQTT 模块头文件
 * 用于接收无人机遥测数据，支持时间同步和位姿插值
 * 
 * 依赖: mosquitto, jsoncpp
 * 安装: sudo apt-get install libmosquittopp-dev libmosquitto-dev libjsoncpp-dev
 * 编译时链接: -lmosquittopp -lmosquitto -ljsoncpp
 */

#ifndef MQTT_MODULE_H
#define MQTT_MODULE_H

#include <string>
#include <vector>
#include <map>
#include <deque>
#include <mutex>
#include <set>
#include <atomic>
#include <thread>
#include <functional>
#include <memory>
#include <cmath>
#include <chrono>
#include <array>

namespace mqtt_module {

// ==========================================
// 1. 数据模型定义
// ==========================================

/**
 * 无人机坐标数据
 */
struct DroneCoordinates {
    double latitude = 0.0;
    double longitude = 0.0;
    double altitude = 0.0;              // Absolute ellipsoid height (OSD data.height).
    double elevation = 0.0;             // Height relative to the takeoff point.
    double laser_target_altitude = 0.0; // Absolute altitude measured at the laser target.
    double laser_target_distance = 0.0;
    int laser_target_error_state = -1;
    bool laser_target_valid = false;
    double heading = 0.0;    // 航向角 (0=正北, 90=正东)
    double pitch = 0.0;      // 机身俯仰角
    double roll = 0.0;       // 机身横滚角
    double timestamp = 0.0;  // 时间戳 (毫秒)
};

/**
 * 云台姿态数据
 */
struct GimbalAttitude {
    double pitch = 0.0;      // 云台俯仰角 (0=平视, -90=垂直向下)
    double roll = 0.0;       // 云台横滚角
    double yaw = 0.0;        // 云台偏航角 (0=正北)
    double timestamp = 0.0;
};

/**
 * 无人机完整状态
 */
struct DroneStatus {
    std::string device_sn;
    bool is_online = false;
    int battery_level = 0;
    double timestamp = 0.0;
    DroneCoordinates coordinates;
    GimbalAttitude gimbal_attitude;
    double zoom_factor = 1.0;
};

/**
 * 用于插值计算的位姿数据
 */
struct PoseData {
    double latitude = 0.0;
    double longitude = 0.0;
    double altitude = 0.0;
    double elevation = 0.0;
    double laser_target_altitude = 0.0;
    double laser_target_distance = 0.0;
    int laser_target_error_state = -1;
    bool laser_target_valid = false;
    double heading = 0.0;
    double gimbal_pitch = 0.0;
    double gimbal_roll = 0.0;
    double gimbal_yaw = 0.0;
    double drone_pitch = 0.0;
    double drone_roll = 0.0;
    int battery = 0;
    double zoom_factor = 1.0;
    double timestamp = 0.0;
    bool valid = false;
};

struct MQTTDebugSnapshot {
    std::string device_sn;

    std::string osd_topic;
    std::string osd_payload;
    double osd_server_recv_ts = 0.0;

    std::string status_topic;
    std::string status_payload;
    double status_server_recv_ts = 0.0;

    std::string state_topic;
    std::string state_payload;
    double state_server_recv_ts = 0.0;
};

/**
 * 地理坐标转换结果
 */
struct GeoPoint {
    std::string id;
    double latitude = 0.0;
    double longitude = 0.0;
    bool valid = false;
    std::string message = "success";
};

// ==========================================
// 2. 卡尔曼滤波器 (时间同步)
// ==========================================

class KalmanTimeSync {
public:
    KalmanTimeSync(double process_noise = 1e-5, double measure_noise = 100.0);
    
    /**
     * 更新滤波器并返回平滑后的偏移量
     */
    double update(double measurement);
    
    /**
     * 获取当前平滑后的偏移量
     */
    double getSmoothedOffset() const { return offset_; }
    
private:
    double offset_ = 0.0;      // 估计的时间偏移
    double P_ = 1.0;           // 估计误差协方差
    double Q_;                 // 过程噪声
    double R_;                 // 测量噪声
    bool is_initialized_ = false;
};

// ==========================================
// 3. 时间同步遥测缓冲区
// ==========================================

class TimeSyncedTelemetryBuffer {
public:
    /**
     * @param max_age_seconds 缓存最大时长(秒)
     * @param max_gap_tolerance_ms 最大断连容忍(毫秒)
     */
    TimeSyncedTelemetryBuffer(int max_age_seconds = 60, int max_gap_tolerance_ms = 2000);
    
    /**
     * 添加遥测数据
     * @param drone_timestamp_ms 无人机原始时间戳(毫秒)
     * @param data 位姿数据
     * @param server_recv_time_ms 服务器接收时间(毫秒)
     */
    void add(double drone_timestamp_ms, const PoseData& data, double server_recv_time_ms = 0);
    
    /**
     * 获取与视频帧对齐的位姿数据
     * @param video_capture_ts_server 视频帧服务器时间戳(毫秒)
     * @return 插值后的位姿数据
     */
    PoseData getAlignedData(double video_capture_ts_server);
    
    /**
     * 清空缓冲区
     */
    void clear();
    
    /**
     * 获取缓冲区大小
     */
    size_t size() const;
    
    /**
     * 检查缓冲区是否为空
     */
    bool empty() const;
    
private:
    PoseData interpolate(double query_ts);
    PoseData mathInterpolate(const PoseData& d0, const PoseData& d1, double alpha, double ts);
    
    // 四元数与欧拉角转换 (用于云台SLERP插值)
    std::array<double, 4> eulerToQuaternion(double yaw_deg, double pitch_deg, double roll_deg);
    std::array<double, 3> quaternionToEuler(const std::array<double, 4>& q);
    std::array<double, 4> slerp(const std::array<double, 4>& q0, const std::array<double, 4>& q1, double t);
    
    mutable std::mutex lock_;
    std::deque<double> timestamps_;
    std::deque<PoseData> datas_;
    
    double max_age_ms_;
    double max_gap_tolerance_ms_;
    
    KalmanTimeSync time_kalman_;
};

// ==========================================
// 4. MQTT 配置
// ==========================================

struct MQTTConfig {
    std::string host = "112.30.185.72";
    int port = 21883;
    std::string username = "admin";
    std::string password = "geovis123+";
    int keepalive = 60;
    int buffer_history_seconds = 300;
    int max_gap_tolerance_ms = 4000;
    std::string target_device_sn;
    std::string target_gateway_sn;
};

// ==========================================
// 5. MQTT 客户端类
// ==========================================

// 前向声明
class MosquittoClient;

class MQTTClient {
    friend class MosquittoClient;  // 允许 MosquittoClient 访问私有成员
    
public:
    using StatusCallback = std::function<void(const DroneStatus&)>;
    
    MQTTClient();
    ~MQTTClient();
    
    /**
     * 设置配置
     */
    void setConfig(const MQTTConfig& config);
    
    /**
     * 获取当前配置
     */
    MQTTConfig getConfig() const;
    
    /**
     * 建立MQTT连接
     * @return 是否连接成功
     */
    bool connect();
    
    /**
     * 断开连接
     */
    void disconnect();
    
    /**
     * 检查连接状态
     */
    bool isConnected() const { return is_connected_.load(); }
    
    /**
     * 切换目标设备
     * @param new_sn 新的设备序列号
     * @return 是否切换成功
     */
    bool switchDevice(const std::string& new_sn);
    
    /**
     * 获取当前设备SN
     */
    std::string getCurrentDeviceSN() const;

    /**
     * 获取当前机场SN
     */
    std::string getCurrentGatewaySN() const;
    
    /**
     * 设置状态回调函数
     */
    void setStatusCallback(StatusCallback callback);
    
    /**
     * 获取插值后的位姿数据
     * @param video_server_ts 视频帧时间戳(毫秒)
     * @return 插值后的位姿数据
     */
    PoseData getInterpolatedPose(double video_server_ts);
    PoseData getInterpolatedPose(const std::string& device_sn, double video_server_ts);
    
    /**
     * 获取当前状态
     */
    DroneStatus getCurrentStatus() const;
    DroneStatus getCurrentStatus(const std::string& device_sn) const;

    /**
     * 获取设备最近收到的 MQTT 原始消息快照
     */
    MQTTDebugSnapshot getDebugSnapshot(const std::string& device_sn) const;
    
    /**
     * 检查设备是否在线
     */
    bool checkDeviceOnline(const std::string& device_sn);

    /**
     * 为多路视频流注册设备订阅
     */
    void ensureDeviceSubscribed(const std::string& device_sn);

    /**
     * 释放多路视频流对设备订阅的引用
     */
    void releaseDeviceSubscription(const std::string& device_sn);
    
private:
    struct DeviceTelemetryState {
        DroneStatus status;
        std::shared_ptr<TimeSyncedTelemetryBuffer> history_buffer;
    };

    // MQTT回调处理
    void onConnect(int rc);
    void onDisconnect(int rc);
    void onMessage(const std::string& topic, const std::string& payload);
    
    // Topic 订阅管理
    void subscribeTopicsLocked(const std::string& device_sn);
    void unsubscribeTopicsLocked(const std::string& device_sn);
    
    // 消息处理
    void handleOsdMessage(const std::string& device_sn, const std::string& payload, double server_recv_ts);
    void handleStatusMessage(const std::string& device_sn, const std::string& payload, double server_recv_ts);
    void handleStateMessage(const std::string& device_sn, const std::string& payload, double server_recv_ts);
    
    // 触发回调
    void triggerStatusCallback(const std::string& device_sn);
    
    // MQTT 线程函数
    void mqttThreadFunc();

    DeviceTelemetryState& getOrCreateDeviceStateLocked(const std::string& device_sn);
    
    MQTTConfig config_;
    std::string current_sn_;
    std::string current_gateway_sn_;
    std::map<std::string, DeviceTelemetryState> device_states_;
    std::map<std::string, MQTTDebugSnapshot> device_debug_snapshots_;
    std::map<std::string, size_t> stream_device_ref_counts_;
    std::set<std::string> subscribed_device_sns_;
    
    std::atomic<bool> is_connected_{false};
    std::atomic<bool> should_stop_{false};
    std::atomic<int> buffer_history_seconds_{300};
    std::atomic<int> max_gap_tolerance_ms_{4000};
    
    mutable std::mutex config_mutex_;
    mutable std::mutex status_mutex_;
    // Connection teardown must not hold config_mutex_ while joining callbacks.
    std::recursive_mutex lifecycle_mutex_;
    
    StatusCallback status_callback_;

    // MQTT 客户端句柄 (使用 void* 避免头文件依赖)
    void* mqtt_client_ = nullptr;
    std::thread mqtt_thread_;
};

// ==========================================
// 6. 地理坐标转换工具
// ==========================================

class GeoUtils {
public:
    /**
     * 计算动态水平视场角
     * @param base_hfov_deg 基础视场角(度)
     * @param zoom_factor 变焦倍数
     * @return 当前视场角(度)
     */
    static double calculateDynamicHFOV(double base_hfov_deg, double zoom_factor);
    
    /**
     * 批量将像素坐标转换为GPS坐标
     * @param u_arr 像素横坐标数组
     * @param v_arr 像素纵坐标数组
     * @param img_w 图像宽度
     * @param img_h 图像高度
     * @param hfov_deg 水平视场角(度)
     * @param drone_lat 无人机纬度
     * @param drone_lon 无人机经度
     * @param drone_alt 无人机相对高度(米)
     * @param gimbal_pitch 云台俯仰角
     * @param gimbal_roll 云台横滚角
     * @param gimbal_yaw 云台偏航角
     * @param target_alt 目标地面海拔(米)
     * @param min_depression_angle 最小俯角阈值(度)
     * @return 经纬度对的向量
     */
    static std::vector<std::pair<double, double>> pixelToWorldBatch(
        const std::vector<double>& u_arr,
        const std::vector<double>& v_arr,
        int img_w, int img_h,
        double hfov_deg,
        double drone_lat, double drone_lon, double drone_alt,
        double gimbal_pitch, double gimbal_roll, double gimbal_yaw,
        double target_alt = 0.0,
        double min_depression_angle = 5.0
    );
    
    /**
     * 单点像素坐标转GPS坐标
     */
    static std::pair<double, double> pixelToWorld(
        double u, double v,
        int img_w, int img_h,
        double hfov_deg,
        double drone_lat, double drone_lon, double drone_alt,
        double gimbal_pitch, double gimbal_roll, double gimbal_yaw,
        double target_alt = 0.0,
        double min_depression_angle = 5.0
    );
    
private:
    static constexpr double R_EARTH = 6378137.0;  // 地球半径(米)
    static constexpr double PI = 3.14159265358979323846;
    
    static double radians(double deg) { return deg * PI / 180.0; }
    static double degrees(double rad) { return rad * 180.0 / PI; }
};

// ==========================================
// 7. 全局 MQTT 服务实例
// ==========================================

/**
 * 获取全局 MQTT 客户端实例
 */
MQTTClient& getMQTTService();

/**
 * 初始化 MQTT 服务
 * @param config MQTT 配置
 * @return 是否初始化成功
 */
bool initMQTTService(const MQTTConfig& config);

/**
 * 停止 MQTT 服务
 */
void stopMQTTService();

} // namespace mqtt_module

#endif // MQTT_MODULE_H
