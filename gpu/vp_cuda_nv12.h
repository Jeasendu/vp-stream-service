#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace vp_gpu {

// NV12 图像，两块显存都在本进程的 CUDA 主上下文里。
// 解码器给出的 CUDA 指针先拷到这里，后面的预处理、画框、编码不再回内存。
class Nv12Frame {
public:
    Nv12Frame(int width, int height);
    ~Nv12Frame();

    Nv12Frame(const Nv12Frame&) = delete;
    Nv12Frame& operator=(const Nv12Frame&) = delete;

    int width = 0;
    int height = 0;
    size_t pitch_y = 0;
    size_t pitch_uv = 0;
    unsigned char* y = nullptr;
    unsigned char* uv = nullptr;

    void copy_from_device(const void* src_y, size_t src_pitch_y,
                          const void* src_uv, size_t src_pitch_uv);
    std::shared_ptr<Nv12Frame> clone() const;
};

struct GpuBox {
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
    unsigned char Y = 0;
    unsigned char U = 0;
    unsigned char V = 0;
    char text[32] = {};
};

void letterbox_nv12_to_nchw(const Nv12Frame& src, float* dst_nchw,
                            int net_w, int net_h,
                            float& scale, float& pad_x, float& pad_y);

void draw_boxes_nv12(Nv12Frame& frame, const std::vector<GpuBox>& boxes);

// 与 CPU 后处理相同的框。坐标是原图像素，左上角可落在画面外，调用方再裁剪。
struct YoloCand {
    float x1 = 0.f;
    float y1 = 0.f;
    float x2 = 0.f;
    float y2 = 0.f;
    float score = 0.f;
    int cls = 0;
};

// YOLO 原始输出 [1,C,N] 或 [1,N,C] 已在显存。解码、置信度过滤、按类贪心 NMS 都在 CUDA 上完成。
struct YoloPostParams {
    const float* output = nullptr;
    int channels_first = 1;
    int num_anchors = 0;
    int num_classes = 0;
    int net_w = 0;
    int net_h = 0;
    float scale = 1.f;
    float pad_x = 0.f;
    float pad_y = 0.f;
    float conf = 0.25f;
    float nms = 0.45f;
    int max_out = 128;
    int gpu_id = 0;
};

class YoloCudaNms {
public:
    YoloCudaNms();
    ~YoloCudaNms();

    YoloCudaNms(const YoloCudaNms&) = delete;
    YoloCudaNms& operator=(const YoloCudaNms&) = delete;

    // host_out 至少能放下 max_out 个框。返回写入个数。
    int decode_and_nms(const YoloPostParams& params, YoloCand* host_out);

private:
    struct Buffers;
    Buffers* buf_ = nullptr;
    void ensure(int anchors, int max_out);
};

}
