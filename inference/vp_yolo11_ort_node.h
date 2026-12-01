#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "../nodes/vp_node.h"

#ifdef VP_GPU_PIPE
namespace vp_gpu {
class YoloCudaNms;
}
#endif

namespace vp_nodes {
    /**
     * YOLOv11 检测（ONNX Runtime CUDA EP）。
     *
     * 模型：不带 NMS 的 ONNX（FP32/FP16），输出 [1,C,N] 或 [1,N,C]。
     * - GPU 帧：letterbox / 推理 / 解码 / NMS 尽量在 CUDA，框回主机
     * - CPU 帧：预处理与 NMS 在 CPU，推理走 CUDA EP
     *
     * reload_model：同流热切换；推理持 shared_lock，切换时 unique_lock 短暂阻塞。
     */
    class vp_yolo11_ort_node final : public vp_node {
    public:
        vp_yolo11_ort_node(const std::string& node_name,
                           const std::string& model_path,
                           const std::vector<std::string>& class_names = {},
                           int gpu_id = 0,
                           float conf_threshold = 0.25f,
                           float nms_threshold = 0.45f);
        ~vp_yolo11_ort_node() override;

        vp_yolo11_ort_node(const vp_yolo11_ort_node&) = delete;
        vp_yolo11_ort_node& operator=(const vp_yolo11_ort_node&) = delete;

        /** 热加载新权重与类别名（flag2） */
        void reload_model(const std::string& model_path,
                          const std::vector<std::string>& class_names = {});
        std::string model_path() const;
        std::vector<std::string> class_names() const;

    protected:
        std::shared_ptr<vp_objects::vp_meta> handle_frame_meta(
            std::shared_ptr<vp_objects::vp_frame_meta> meta) override;

    private:
        void load_model(const std::string& model_path);
        void describe_output(const std::vector<int64_t>& shape);
        void letterbox_nchw(const cv::Mat& bgr, std::vector<float>& nchw,
                            float& scale, float& pad_x, float& pad_y) const;
        void decode(const float* data, int src_w, int src_h, float scale,
                    float pad_x, float pad_y,
                    std::vector<vp_objects::vp_detection>& out) const;
#ifdef VP_GPU_PIPE
        void run_on_gpu(std::shared_ptr<vp_objects::vp_frame_meta> meta);
#endif
        float at(const float* data, int channel, int anchor) const;

        std::unique_ptr<Ort::Env> env_;
        std::unique_ptr<Ort::Session> session_;
        std::string input_name_;
        std::string output_name_;
        std::array<int64_t, 4> input_shape_{1, 3, 640, 640};
        std::array<int64_t, 3> output_shape_{1, 0, 0};
        bool cuda_provider_ = false;
        bool input_fp16_ = false;
        bool output_fp16_ = false;
        std::vector<uint16_t> input_f16_;
        std::vector<float> output_f32_;

        mutable std::shared_mutex infer_mutex_;
        std::string model_path_;
        int gpu_id_ = 0;
        float conf_threshold_ = 0.25f;
        float nms_threshold_ = 0.45f;
        std::vector<std::string> class_names_;

        int net_w_ = 640;
        int net_h_ = 640;
        int num_classes_ = 0;
        int num_anchors_ = 0;
        bool channels_first_ = true;
        size_t output_elements_ = 0;

        std::atomic<uint64_t> frames_{0};
        std::atomic<uint64_t> errors_{0};
#ifdef VP_GPU_PIPE
        float* d_input_ = nullptr;
        size_t d_input_count_ = 0;
        float* d_output_ = nullptr;
        size_t d_output_count_ = 0;
        std::unique_ptr<vp_gpu::YoloCudaNms> gpu_nms_;
        bool gpu_bind_disabled_ = false;
        bool gpu_post_logged_ = false;
        bool gpu_host_output_warned_ = false;
#endif
    };
}
