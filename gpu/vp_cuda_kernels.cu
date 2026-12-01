#include "vp_cuda_nv12.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

namespace vp_gpu {
namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void copy_plane(void* dst, size_t dst_pitch, const void* src, size_t src_pitch,
                size_t width_bytes, size_t height) {
    check_cuda(cudaMemcpy2D(dst, dst_pitch, src, src_pitch, width_bytes, height,
                            cudaMemcpyDeviceToDevice),
               "cudaMemcpy2D");
}

__global__ void letterbox_kernel(const unsigned char* y, size_t pitch_y,
                                 const unsigned char* uv, size_t pitch_uv,
                                 int src_w, int src_h,
                                 float* dst, int net_w, int net_h,
                                 int left, int top, int rw, int rh, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int ypx = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= net_w || ypx >= net_h) return;

    float r = 114.f / 255.f;
    float g = r;
    float b = r;
    if (x >= left && x < left + rw && ypx >= top && ypx < top + rh) {
        const int ix = min(src_w - 1, max(0, (int)((x - left) / scale)));
        const int iy = min(src_h - 1, max(0, (int)((ypx - top) / scale)));
        const float Yv = (float)y[iy * pitch_y + ix];
        const int uv_index = (iy / 2) * pitch_uv + (ix / 2) * 2;
        const float U = (float)uv[uv_index] - 128.f;
        const float V = (float)uv[uv_index + 1] - 128.f;
        const float Ys = (Yv - 16.f) * (255.f / 219.f);
        r = fminf(255.f, fmaxf(0.f, Ys + 1.5748f * V));
        g = fminf(255.f, fmaxf(0.f, Ys - 0.1873f * U - 0.4681f * V));
        b = fminf(255.f, fmaxf(0.f, Ys + 1.8556f * U));
        r /= 255.f;
        g /= 255.f;
        b /= 255.f;
    }
    const int plane = net_w * net_h;
    const int offset = ypx * net_w + x;
    dst[offset] = r;
    dst[plane + offset] = g;
    dst[2 * plane + offset] = b;
}

__device__ unsigned char glyph_bits(char ch, int row) {
    if (row < 0 || row > 7) return 0;
    const unsigned char table[][8] = {
        {0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00},
        {0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00},
        {0x3C, 0x66, 0x06, 0x0C, 0x18, 0x30, 0x7E, 0x00},
        {0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00},
        {0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00},
        {0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00},
        {0x1C, 0x30, 0x60, 0x7C, 0x66, 0x66, 0x3C, 0x00},
        {0x7E, 0x06, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00},
        {0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00},
        {0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00},
    };
    int index = -1;
    if (ch >= '0' && ch <= '9') index = ch - '0';
    if (index < 0) {
        if (ch == '.') return row == 6 || row == 7 ? 0x18 : 0;
        if (ch == '-') return row == 3 ? 0x7E : 0;
        if (ch == 'c' || ch == 'C') {
            const unsigned char g[8] = {0x00, 0x00, 0x3C, 0x60, 0x60, 0x66, 0x3C, 0x00};
            return g[row];
        }
        if (ch == 'l' || ch == 'L') {
            const unsigned char g[8] = {0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x0E, 0x00};
            return g[row];
        }
        if (ch == 's' || ch == 'S') {
            const unsigned char g[8] = {0x00, 0x00, 0x3C, 0x60, 0x3C, 0x06, 0x7C, 0x00};
            return g[row];
        }
        return 0;
    }
    return table[index][row];
}

__global__ void draw_kernel(unsigned char* y, size_t pitch_y,
                            unsigned char* uv, size_t pitch_uv,
                            int width, int height,
                            const GpuBox* boxes, int box_count) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || py >= height) return;

    for (int i = 0; i < box_count; ++i) {
        const GpuBox box = boxes[i];
        const int x2 = box.x + box.w;
        const int y2 = box.y + box.h;
        const bool border = x >= box.x && x < x2 && py >= box.y && py < y2 &&
                            (x < box.x + 2 || x >= x2 - 2 || py < box.y + 2 || py >= y2 - 2);
        int text_len = 0;
        while (text_len < 31 && box.text[text_len] != 0) ++text_len;
        const int tx = box.x;
        const int ty = box.y - 10;
        const bool label = text_len > 0 && x >= tx && x < tx + text_len * 8 && py >= ty && py < ty + 8;
        if (!border && !label) continue;

        unsigned char Yv = box.Y;
        unsigned char Uv = box.U;
        unsigned char Vv = box.V;
        if (label) {
            const int lx = x - tx;
            const int ly = py - ty;
            const unsigned char bits = glyph_bits(box.text[lx / 8], ly);
            const bool on = (bits & (0x80 >> (lx % 8))) != 0;
            if (on) {
                Yv = 235;
                Uv = 128;
                Vv = 128;
            }
        }
        y[py * pitch_y + x] = Yv;
        if ((x % 2) == 0 && (py % 2) == 0) {
            unsigned char* pair = uv + (py / 2) * pitch_uv + x;
            pair[0] = Uv;
            pair[1] = Vv;
        }
        return;
    }
}

constexpr int kNmsMaxKeep = 128;

__device__ float yolo_at(const float* data, int channels_first, int num_anchors,
                         int num_classes, int channel, int anchor) {
    if (channels_first) {
        return data[static_cast<size_t>(channel) * static_cast<size_t>(num_anchors) + anchor];
    }
    return data[static_cast<size_t>(anchor) * static_cast<size_t>(4 + num_classes) + channel];
}

__device__ float yolo_iou(const YoloCand& a, const YoloCand& b) {
    const float x1 = fmaxf(a.x1, b.x1);
    const float y1 = fmaxf(a.y1, b.y1);
    const float x2 = fminf(a.x2, b.x2);
    const float y2 = fminf(a.y2, b.y2);
    const float w = fmaxf(0.f, x2 - x1);
    const float h = fmaxf(0.f, y2 - y1);
    const float inter = w * h;
    const float area_a = fmaxf(0.f, a.x2 - a.x1) * fmaxf(0.f, a.y2 - a.y1);
    const float area_b = fmaxf(0.f, b.x2 - b.x1) * fmaxf(0.f, b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return uni <= 0.f ? 0.f : inter / uni;
}

__device__ float yolo_activate(float value, int need_sigmoid) {
    if (!need_sigmoid) return value;
    return 1.f / (1.f + expf(-value));
}

// 与 CPU 解码同一套抽样：判断坐标是否归一化、类别分是否还要过 sigmoid。
__global__ void yolo_probe_kernel(const float* data, int anchors, int classes,
                                  int channels_first, int* flags) {
    float max_coord = 0.f;
    const int step = max(1, anchors / 64);
    for (int i = 0; i < anchors; i += step) {
        max_coord = fmaxf(max_coord, fabsf(yolo_at(data, channels_first, anchors, classes, 0, i)));
        max_coord = fmaxf(max_coord, fabsf(yolo_at(data, channels_first, anchors, classes, 1, i)));
        max_coord = fmaxf(max_coord, fabsf(yolo_at(data, channels_first, anchors, classes, 2, i)));
        max_coord = fmaxf(max_coord, fabsf(yolo_at(data, channels_first, anchors, classes, 3, i)));
    }
    int need_sigmoid = 0;
    const int probe = min(anchors, 32);
    for (int i = 0; i < probe; ++i) {
        const float score = yolo_at(data, channels_first, anchors, classes, 4, i);
        if (score < -0.1f || score > 1.5f) need_sigmoid = 1;
    }
    flags[0] = max_coord <= 2.f ? 1 : 0;
    flags[1] = need_sigmoid;
}

__global__ void yolo_decode_kernel(const float* data, int anchors, int classes,
                                   int channels_first, int net_w, int net_h,
                                   float scale, float pad_x, float pad_y, float conf,
                                   const int* flags, YoloCand* out, int* counter, int cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= anchors) return;

    const int normalized = flags[0];
    const int need_sigmoid = flags[1];
    int best_cls = 0;
    float best = yolo_activate(yolo_at(data, channels_first, anchors, classes, 4, i), need_sigmoid);
    for (int c = 1; c < classes; ++c) {
        const float score = yolo_activate(
            yolo_at(data, channels_first, anchors, classes, 4 + c, i), need_sigmoid);
        if (score > best) {
            best = score;
            best_cls = c;
        }
    }
    if (best < conf) return;

    float cx = yolo_at(data, channels_first, anchors, classes, 0, i);
    float cy = yolo_at(data, channels_first, anchors, classes, 1, i);
    float bw = yolo_at(data, channels_first, anchors, classes, 2, i);
    float bh = yolo_at(data, channels_first, anchors, classes, 3, i);
    if (normalized) {
        cx *= static_cast<float>(net_w);
        cy *= static_cast<float>(net_h);
        bw *= static_cast<float>(net_w);
        bh *= static_cast<float>(net_h);
    }

    YoloCand item;
    item.x1 = (cx - bw * 0.5f - pad_x) / scale;
    item.y1 = (cy - bh * 0.5f - pad_y) / scale;
    item.x2 = (cx + bw * 0.5f - pad_x) / scale;
    item.y2 = (cy + bh * 0.5f - pad_y) / scale;
    item.score = best;
    item.cls = best_cls;

    const int slot = atomicAdd(counter, 1);
    if (slot < cap) out[slot] = item;
}

// 分数已降序。一个 warp 按保留框做类内 IoU，和 CPU 的贪心 NMS 同一规则，最多留 128 个。
__global__ void yolo_greedy_nms_kernel(const YoloCand* boxes, int count, float thr, int max_out,
                                       YoloCand* kept_out, int* kept_count) {
    const int lane = threadIdx.x;
    __shared__ YoloCand kept[kNmsMaxKeep];
    __shared__ int kept_n;
    if (lane == 0) kept_n = 0;
    __syncwarp();

    for (int i = 0; i < count; ++i) {
        const YoloCand cand = boxes[i];
        int overlap = 0;
        const int limit = kept_n;
        for (int j = lane; j < limit; j += 32) {
            if (kept[j].cls == cand.cls && yolo_iou(kept[j], cand) > thr) overlap = 1;
        }
        const unsigned bits = __ballot_sync(0xffffffff, overlap);
        if (lane == 0 && bits == 0 && kept_n < max_out) {
            kept[kept_n] = cand;
            ++kept_n;
        }
        __syncwarp();
        if (kept_n >= max_out) break;
    }

    if (lane == 0) {
        *kept_count = kept_n;
        for (int i = 0; i < kept_n; ++i) kept_out[i] = kept[i];
    }
}

}

struct ScoreGreater {
    __host__ __device__ bool operator()(const YoloCand& a, const YoloCand& b) const {
        return a.score > b.score;
    }
};

Nv12Frame::Nv12Frame(int w, int h) : width(w), height(h) {
    check_cuda(cudaSetDevice(0), "cudaSetDevice");
    check_cuda(cudaMallocPitch(reinterpret_cast<void**>(&y), &pitch_y, width, height), "cudaMallocPitch y");
    check_cuda(cudaMallocPitch(reinterpret_cast<void**>(&uv), &pitch_uv, width, height / 2), "cudaMallocPitch uv");
}

Nv12Frame::~Nv12Frame() {
    cudaFree(y);
    cudaFree(uv);
}

void Nv12Frame::copy_from_device(const void* src_y, size_t src_pitch_y,
                                 const void* src_uv, size_t src_pitch_uv) {
    copy_plane(y, pitch_y, src_y, src_pitch_y, width, height);
    copy_plane(uv, pitch_uv, src_uv, src_pitch_uv, width, height / 2);
}

std::shared_ptr<Nv12Frame> Nv12Frame::clone() const {
    auto out = std::make_shared<Nv12Frame>(width, height);
    out->copy_from_device(y, pitch_y, uv, pitch_uv);
    return out;
}

void letterbox_nv12_to_nchw(const Nv12Frame& src, float* dst_nchw,
                            int net_w, int net_h,
                            float& scale, float& pad_x, float& pad_y) {
    scale = std::min(static_cast<float>(net_w) / src.width,
                     static_cast<float>(net_h) / src.height);
    const int rw = std::max(1, static_cast<int>(std::round(src.width * scale)));
    const int rh = std::max(1, static_cast<int>(std::round(src.height * scale)));
    const int left = static_cast<int>(std::round((net_w - rw) * 0.5f - 0.1f));
    const int top = static_cast<int>(std::round((net_h - rh) * 0.5f - 0.1f));
    pad_x = static_cast<float>(left);
    pad_y = static_cast<float>(top);

    dim3 block(16, 16);
    dim3 grid((net_w + 15) / 16, (net_h + 15) / 16);
    letterbox_kernel<<<grid, block>>>(src.y, src.pitch_y, src.uv, src.pitch_uv,
                                      src.width, src.height, dst_nchw,
                                      net_w, net_h, left, top, rw, rh, scale);
    check_cuda(cudaGetLastError(), "letterbox kernel");
    check_cuda(cudaDeviceSynchronize(), "letterbox sync");
}

void draw_boxes_nv12(Nv12Frame& frame, const std::vector<GpuBox>& boxes) {
    if (boxes.empty()) return;
    GpuBox* device_boxes = nullptr;
    check_cuda(cudaMalloc(&device_boxes, boxes.size() * sizeof(GpuBox)), "cudaMalloc boxes");
    check_cuda(cudaMemcpy(device_boxes, boxes.data(), boxes.size() * sizeof(GpuBox),
                          cudaMemcpyHostToDevice),
               "copy boxes");
    dim3 block(16, 16);
    dim3 grid((frame.width + 15) / 16, (frame.height + 15) / 16);
    draw_kernel<<<grid, block>>>(frame.y, frame.pitch_y, frame.uv, frame.pitch_uv,
                                 frame.width, frame.height, device_boxes,
                                 static_cast<int>(boxes.size()));
    check_cuda(cudaGetLastError(), "draw kernel");
    check_cuda(cudaDeviceSynchronize(), "draw sync");
    cudaFree(device_boxes);
}

struct YoloCudaNms::Buffers {
    YoloCand* compact = nullptr;
    YoloCand* kept = nullptr;
    int* counter = nullptr;
    int* probe = nullptr;
    int* keep_count = nullptr;
    int cap_anchors = 0;
    int cap_keep = 0;
};

YoloCudaNms::YoloCudaNms() : buf_(new Buffers) {}

YoloCudaNms::~YoloCudaNms() {
    if (!buf_) return;
    cudaFree(buf_->compact);
    cudaFree(buf_->kept);
    cudaFree(buf_->counter);
    cudaFree(buf_->probe);
    cudaFree(buf_->keep_count);
    delete buf_;
    buf_ = nullptr;
}

void YoloCudaNms::ensure(int anchors, int max_out) {
    if (anchors > buf_->cap_anchors) {
        YoloCand* compact = nullptr;
        int* counter = nullptr;
        int* probe = nullptr;
        check_cuda(cudaMalloc(&compact, sizeof(YoloCand) * static_cast<size_t>(anchors)), "nms compact");
        if (cudaMalloc(&counter, sizeof(int)) != cudaSuccess ||
            cudaMalloc(&probe, sizeof(int) * 2) != cudaSuccess) {
            cudaFree(compact);
            cudaFree(counter);
            cudaFree(probe);
            throw std::runtime_error("分配 NMS 缓冲失败");
        }
        cudaFree(buf_->compact);
        cudaFree(buf_->counter);
        cudaFree(buf_->probe);
        buf_->compact = compact;
        buf_->counter = counter;
        buf_->probe = probe;
        buf_->cap_anchors = anchors;
    }
    if (max_out > buf_->cap_keep) {
        YoloCand* kept = nullptr;
        int* keep_count = nullptr;
        check_cuda(cudaMalloc(&kept, sizeof(YoloCand) * static_cast<size_t>(max_out)), "nms kept");
        if (cudaMalloc(&keep_count, sizeof(int)) != cudaSuccess) {
            cudaFree(kept);
            throw std::runtime_error("分配 NMS 结果缓冲失败");
        }
        cudaFree(buf_->kept);
        cudaFree(buf_->keep_count);
        buf_->kept = kept;
        buf_->keep_count = keep_count;
        buf_->cap_keep = max_out;
    }
}

int YoloCudaNms::decode_and_nms(const YoloPostParams& params, YoloCand* host_out) {
    if (!params.output || params.num_anchors <= 0 || params.num_classes <= 0 || !host_out) {
        return 0;
    }
    int max_out = params.max_out;
    if (max_out > kNmsMaxKeep) max_out = kNmsMaxKeep;
    if (max_out <= 0) return 0;
    if (params.scale == 0.f) {
        throw std::runtime_error("letterbox scale 为 0");
    }

    check_cuda(cudaSetDevice(params.gpu_id), "cudaSetDevice");
    ensure(params.num_anchors, max_out);

    yolo_probe_kernel<<<1, 1>>>(params.output, params.num_anchors, params.num_classes,
                                params.channels_first, buf_->probe);
    check_cuda(cudaGetLastError(), "yolo probe");
    check_cuda(cudaMemset(buf_->counter, 0, sizeof(int)), "nms counter reset");

    const int threads = 256;
    const int blocks = (params.num_anchors + threads - 1) / threads;
    yolo_decode_kernel<<<blocks, threads>>>(
        params.output, params.num_anchors, params.num_classes, params.channels_first,
        params.net_w, params.net_h, params.scale, params.pad_x, params.pad_y, params.conf,
        buf_->probe, buf_->compact, buf_->counter, params.num_anchors);
    check_cuda(cudaGetLastError(), "yolo decode");

    int count = 0;
    check_cuda(cudaMemcpy(&count, buf_->counter, sizeof(int), cudaMemcpyDeviceToHost), "nms count");
    if (count <= 0) return 0;
    if (count > params.num_anchors) count = params.num_anchors;

    thrust::sort(thrust::device,
                 thrust::device_pointer_cast(buf_->compact),
                 thrust::device_pointer_cast(buf_->compact) + count,
                 ScoreGreater{});

    yolo_greedy_nms_kernel<<<1, 32>>>(buf_->compact, count, params.nms, max_out,
                                      buf_->kept, buf_->keep_count);
    check_cuda(cudaGetLastError(), "yolo nms");

    int kept = 0;
    check_cuda(cudaMemcpy(&kept, buf_->keep_count, sizeof(int), cudaMemcpyDeviceToHost), "nms kept count");
    if (kept <= 0) return 0;
    if (kept > max_out) kept = max_out;
    check_cuda(cudaMemcpy(host_out, buf_->kept, sizeof(YoloCand) * static_cast<size_t>(kept),
                          cudaMemcpyDeviceToHost),
               "nms D2H");
    return kept;
}

}
