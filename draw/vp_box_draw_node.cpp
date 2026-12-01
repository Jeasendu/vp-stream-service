#include "vp_box_draw_node.h"

#include "vp_cjk_text.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include <opencv2/imgproc.hpp>
#ifdef VP_GPU_PIPE
#include <cuda_runtime.h>
#include "../gpu/vp_cuda_nv12.h"
#endif

namespace vp_nodes {

vp_box_draw_node::vp_box_draw_node(const std::string& node_name, float font_scale, int thickness)
    : vp_node(node_name), font_scale_(font_scale), thickness_(thickness) {
    this->initialized();
}

vp_box_draw_node::~vp_box_draw_node() {
    deinitialized();
}

cv::Scalar vp_box_draw_node::color_for_class(int class_id) {
    static const cv::Scalar palette[] = {
        {0, 255, 0},
        {0, 0, 255},
        {255, 128, 0},
        {255, 0, 255},
        {0, 255, 255},
        {255, 255, 0},
        {128, 0, 255},
        {0, 128, 255},
    };
    return palette[(class_id < 0 ? 0 : class_id) % 8];
}

namespace {

bool label_is_ascii(const std::string& s) {
    for (unsigned char c : s) {
        if (c >= 0x80) return false;
    }
    return true;
}

/** 无 freetype 时不用中文 label，避免 Hershey putText 乱码；改用英文 cls{id} */
std::string english_class_name(const vp_objects::vp_detection& det) {
    if (!det.label.empty() && label_is_ascii(det.label)) return det.label;
    return cv::format("cls%d", det.class_id);
}

}  // namespace

std::string vp_box_draw_node::make_label(const vp_objects::vp_detection& det) {
    const std::string name = vp_draw::CjkText::instance().ready()
        ? (det.label.empty() ? cv::format("cls%d", det.class_id) : det.label)
        : english_class_name(det);
    if (det.track_id >= 0) {
        return cv::format("#%d %s %.2f", det.track_id, name.c_str(), det.score);
    }
    return cv::format("%s %.2f", name.c_str(), det.score);
}

void vp_box_draw_node::draw_cpu(std::shared_ptr<vp_objects::vp_frame_meta> meta) {
    meta->osd_frame = meta->frame.clone();
    auto& cjk = vp_draw::CjkText::instance();
    for (const auto& det : meta->detections) {
        const cv::Scalar color = color_for_class(det.class_id);
        cv::rectangle(meta->osd_frame, cv::Rect(det.x, det.y, det.width, det.height),
                      color, thickness_);
        const std::string text = make_label(det);
        const int tx = std::max(0, det.x);
        const int ty = std::max(static_cast<int>(cjk_height_), det.y - 4);
        cjk.put(meta->osd_frame, text, cv::Point(tx, ty),
                cv::Scalar(0, 0, 0), color, 1, cjk_height_);
    }
}

#ifdef VP_GPU_PIPE
namespace {

bool download_nv12_to_bgr(const vp_gpu::Nv12Frame& nv12, cv::Mat& bgr) {
    const int w = nv12.width;
    const int h = nv12.height;
    if (w <= 0 || h <= 0 || !nv12.y || !nv12.uv) return false;
    cv::Mat nv12_host(h + h / 2, w, CV_8UC1);
    if (cudaMemcpy2D(nv12_host.ptr(0), w, nv12.y, nv12.pitch_y, w, h,
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    if (cudaMemcpy2D(nv12_host.ptr(h), w, nv12.uv, nv12.pitch_uv, w, h / 2,
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    cv::cvtColor(nv12_host, bgr, cv::COLOR_YUV2BGR_NV12);
    return !bgr.empty();
}

bool upload_bgr_to_nv12(const cv::Mat& bgr, vp_gpu::Nv12Frame& nv12) {
    if (bgr.empty() || bgr.cols != nv12.width || bgr.rows != nv12.height) return false;
    cv::Mat nv12_host;
    cv::cvtColor(bgr, nv12_host, cv::COLOR_BGR2YUV_I420);
    // I420 → NV12 host
    const int w = bgr.cols;
    const int h = bgr.rows;
    cv::Mat nv12_pack(h + h / 2, w, CV_8UC1);
    std::memcpy(nv12_pack.ptr(0), nv12_host.ptr(0), static_cast<size_t>(w) * h);
    const unsigned char* u = nv12_host.ptr(h);
    const unsigned char* v = nv12_host.ptr(h + h / 4);
    unsigned char* uv = nv12_pack.ptr(h);
    const int chroma = (w / 2) * (h / 2);
    for (int i = 0; i < chroma; ++i) {
        uv[i * 2] = u[i];
        uv[i * 2 + 1] = v[i];
    }
    if (cudaMemcpy2D(nv12.y, nv12.pitch_y, nv12_pack.ptr(0), w, w, h,
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    return cudaMemcpy2D(nv12.uv, nv12.pitch_uv, nv12_pack.ptr(h), w, w, h / 2,
                        cudaMemcpyHostToDevice) == cudaSuccess;
}

}  // namespace

void vp_box_draw_node::draw_gpu(std::shared_ptr<vp_objects::vp_frame_meta> meta) {
    // 先画框（GPU）；中文标签走下载→绘制→回传，保证 AI 流可见中文类别
    std::vector<vp_gpu::GpuBox> boxes;
    boxes.reserve(meta->detections.size());
    for (const auto& det : meta->detections) {
        vp_gpu::GpuBox box;
        box.x = det.x;
        box.y = det.y;
        box.w = det.width;
        box.h = det.height;
        const cv::Scalar color = color_for_class(det.class_id);
        const float b = static_cast<float>(color[0]);
        const float g = static_cast<float>(color[1]);
        const float r = static_cast<float>(color[2]);
        box.Y = static_cast<unsigned char>(std::clamp(16.f + 0.257f * r + 0.504f * g + 0.098f * b, 0.f, 255.f));
        box.U = static_cast<unsigned char>(std::clamp(128.f - 0.148f * r - 0.291f * g + 0.439f * b, 0.f, 255.f));
        box.V = static_cast<unsigned char>(std::clamp(128.f + 0.439f * r - 0.368f * g - 0.071f * b, 0.f, 255.f));
        box.text[0] = '\0';  // 中文在后续 BGR 阶段画
        boxes.push_back(box);
    }
    vp_gpu::draw_boxes_nv12(*meta->gpu_nv12, boxes);

    if (!meta->detections.empty()) {
        cv::Mat bgr;
        if (download_nv12_to_bgr(*meta->gpu_nv12, bgr)) {
            auto& cjk = vp_draw::CjkText::instance();
            for (const auto& det : meta->detections) {
                const cv::Scalar color = color_for_class(det.class_id);
                const std::string text = make_label(det);
                const int tx = std::max(0, det.x);
                const int ty = std::max(static_cast<int>(cjk_height_), det.y - 4);
                cjk.put(bgr, text, cv::Point(tx, ty),
                        cv::Scalar(0, 0, 0), color, 1, cjk_height_);
            }
            upload_bgr_to_nv12(bgr, *meta->gpu_nv12);
            meta->osd_frame = bgr;  // 事件存图也可复用
        }
    }
    meta->gpu_osd = true;
}
#endif

std::shared_ptr<vp_objects::vp_meta> vp_box_draw_node::handle_frame_meta(
    std::shared_ptr<vp_objects::vp_frame_meta> meta) {
#ifdef VP_GPU_PIPE
    if (meta && meta->gpu_nv12) {
        draw_gpu(meta);
        return meta;
    }
#endif
    if (!meta || meta->frame.empty()) {
        return meta;
    }
    draw_cpu(meta);
    return meta;
}

}
