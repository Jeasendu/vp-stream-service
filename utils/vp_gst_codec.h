#pragma once

/**
 * @file vp_gst_codec.h
 * @brief 探测本机可用的 GStreamer H.264 编解码组合（与 vp_relay 一致）。
 */

#include <string>

namespace vp_utils {

struct GstCodecChoice {
    std::string decoder;   ///< 如 nvh264dec / avdec_h264
    std::string encoder;   ///< 含可选属性，如 nvh264enc preset=p4 rc-mode=cbr
    int bitrate = 4000;    ///< 传给 rtmp_des 的 bitrate 数值（单位随编码器）
    const char* name = "cpu";
};

/**
 * 解码 / 编码分开选：优先 NVDEC+NVENC，否则 nvdec+x264 / 纯 CPU。
 * 调用前须已 gst_init。
 */
GstCodecChoice pick_gst_codec(int target_kbps = 20000);

}  // namespace vp_utils
