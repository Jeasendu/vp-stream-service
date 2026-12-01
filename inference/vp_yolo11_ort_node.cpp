#include "vp_yolo11_ort_node.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <shared_mutex>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#ifdef VP_GPU_PIPE
#include <cuda_runtime.h>
#include "../gpu/vp_cuda_nv12.h"
#endif

namespace {
    struct Candidate {
        float x1 = 0.f;
        float y1 = 0.f;
        float x2 = 0.f;
        float y2 = 0.f;
        float score = 0.f;
        int cls = 0;
    };

    // IEEE 754 binary16 <-> binary32，避免依赖 CUDA __half。
    uint16_t f32_to_f16(float value) {
        union { float f; uint32_t u; } v{value};
        const uint32_t x = v.u;
        const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000);
        int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
        uint32_t mant = x & 0x7FFFFF;
        if (exp <= 0) {
            if (exp < -10) return sign;
            mant = (mant | 0x800000) >> (1 - exp);
            return static_cast<uint16_t>(sign | (mant >> 13));
        }
        if (exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00 | (mant ? 0x200 : 0));
        }
        return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
    }

    float f16_to_f32(uint16_t h) {
        const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1F;
        uint32_t mant = h & 0x3FF;
        uint32_t bits = 0;
        if (exp == 0) {
            if (mant == 0) {
                bits = sign;
            } else {
                exp = 1;
                while ((mant & 0x400) == 0) {
                    mant <<= 1;
                    --exp;
                }
                mant &= 0x3FF;
                bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
        union { uint32_t u; float f; } v{bits};
        return v.f;
    }

    float iou(const Candidate& a, const Candidate& b) {
        const float x1 = std::max(a.x1, b.x1);
        const float y1 = std::max(a.y1, b.y1);
        const float x2 = std::min(a.x2, b.x2);
        const float y2 = std::min(a.y2, b.y2);
        const float w = std::max(0.f, x2 - x1);
        const float h = std::max(0.f, y2 - y1);
        const float inter = w * h;
        const float area_a = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
        const float area_b = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
        const float uni = area_a + area_b - inter;
        return uni <= 0.f ? 0.f : inter / uni;
    }
}

namespace vp_nodes {

vp_yolo11_ort_node::vp_yolo11_ort_node(const std::string& node_name,
                                       const std::string& model_path,
                                       const std::vector<std::string>& class_names,
                                       int gpu_id,
                                       float conf_threshold,
                                       float nms_threshold)
    : vp_node(node_name),
      gpu_id_(gpu_id),
      conf_threshold_(conf_threshold),
      nms_threshold_(nms_threshold),
      model_path_(model_path),
      class_names_(class_names) {
    load_model(model_path_);
    this->initialized();
}

void vp_yolo11_ort_node::reload_model(const std::string& model_path,
                                      const std::vector<std::string>& class_names) {
    std::unique_lock<std::shared_mutex> lock(infer_mutex_);
#ifdef VP_GPU_PIPE
    if (d_input_) {
        cudaFree(d_input_);
        d_input_ = nullptr;
        d_input_count_ = 0;
    }
    if (d_output_) {
        cudaFree(d_output_);
        d_output_ = nullptr;
        d_output_count_ = 0;
    }
    gpu_nms_.reset();
    gpu_bind_disabled_ = false;
    gpu_post_logged_ = false;
    gpu_host_output_warned_ = false;
#endif
    session_.reset();
    if (!class_names.empty()) {
        class_names_ = class_names;
    } else {
        class_names_.clear();
    }
    model_path_ = model_path;
    load_model(model_path_);
}

std::string vp_yolo11_ort_node::model_path() const {
    std::shared_lock<std::shared_mutex> lock(infer_mutex_);
    return model_path_;
}

std::vector<std::string> vp_yolo11_ort_node::class_names() const {
    std::shared_lock<std::shared_mutex> lock(infer_mutex_);
    return class_names_;
}

vp_yolo11_ort_node::~vp_yolo11_ort_node() {
    // 必须先停 handle 线程，再释放 CUDA / ORT；否则停流时推理还在用显存会 segfault
    deinitialized();
#ifdef VP_GPU_PIPE
    cudaDeviceSynchronize();
    if (d_input_) {
        cudaFree(d_input_);
        d_input_ = nullptr;
        d_input_count_ = 0;
    }
    if (d_output_) {
        cudaFree(d_output_);
        d_output_ = nullptr;
        d_output_count_ = 0;
    }
    gpu_nms_.reset();
#endif
}

void vp_yolo11_ort_node::load_model(const std::string& model_path) {
    std::ifstream file(model_path, std::ios::binary);
    if (!file.good()) {
        throw std::runtime_error("打不开 ONNX 模型: " + model_path);
    }
    file.close();

    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "video_pipe");

    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // GPU 版 ONNX Runtime 才带 CUDAExecutionProvider；若缺失（误装了 CPU 包）
    // 明确告警并退回 CPU，避免静默跑成 CPU 推理。
    const auto providers = Ort::GetAvailableProviders();
    cuda_provider_ = std::find(providers.begin(), providers.end(),
                               std::string("CUDAExecutionProvider")) != providers.end();
    if (cuda_provider_) {
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = gpu_id_;
        cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
        cuda.gpu_mem_limit = static_cast<size_t>(-1);
        cuda.arena_extend_strategy = 0;
        cuda.do_copy_in_default_stream = 1;
        options.AppendExecutionProvider_CUDA(cuda);
    } else {
        VP_WARN("[yolo11_ort] 当前 ONNX Runtime 没有 CUDAExecutionProvider，将退回 CPU 推理。"
                " 请确认安装的是 onnxruntime-linux-x64-gpu，并且 cuDNN 9 可被加载。");
    }

    session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), options);
    if (session_->GetInputCount() != 1 || session_->GetOutputCount() < 1) {
        throw std::runtime_error("模型必须只有 1 个输入且至少 1 个输出");
    }

    Ort::AllocatorWithDefaultOptions allocator;
    auto in_name = session_->GetInputNameAllocated(0, allocator);
    auto out_name = session_->GetOutputNameAllocated(0, allocator);
    input_name_ = in_name.get();
    output_name_ = out_name.get();

    // TypeInfo 必须活到 TensorTypeAndShapeInfo 用完：后者只是未持有所有权的视图。
    auto in_type_info = session_->GetInputTypeInfo(0);
    auto in_info = in_type_info.GetTensorTypeAndShapeInfo();
    const auto in_type = in_info.GetElementType();
    input_fp16_ = (in_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    if (in_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && !input_fp16_) {
        throw std::runtime_error("模型输入必须是 float32 或 float16，实际 elem_type=" +
                                 std::to_string(static_cast<int>(in_type)));
    }
    auto in_shape = in_info.GetShape();
    if (in_shape.size() != 4) {
        throw std::runtime_error("模型输入必须是四维 NCHW [1,3,H,W]");
    }
    if (in_shape[1] > 0 && in_shape[1] != 3) {
        throw std::runtime_error("模型输入通道必须是 3 (NCHW 布局)");
    }
    net_h_ = in_shape[2] > 0 ? static_cast<int>(in_shape[2]) : 640;
    net_w_ = in_shape[3] > 0 ? static_cast<int>(in_shape[3]) : 640;
    input_shape_ = {1, 3, net_h_, net_w_};

    auto out_type_info = session_->GetOutputTypeInfo(0);
    auto out_info = out_type_info.GetTensorTypeAndShapeInfo();
    const auto out_type = out_info.GetElementType();
    output_fp16_ = (out_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    if (out_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && !output_fp16_) {
        throw std::runtime_error("模型输出必须是 float32 或 float16，实际 elem_type=" +
                                 std::to_string(static_cast<int>(out_type)));
    }
    describe_output(out_info.GetShape());

    if (class_names_.empty()) {
        class_names_.resize(static_cast<size_t>(num_classes_));
        for (int i = 0; i < num_classes_; ++i) {
            class_names_[i] = "cls" + std::to_string(i);
        }
    } else if (static_cast<int>(class_names_.size()) < num_classes_) {
        const size_t old = class_names_.size();
        class_names_.resize(static_cast<size_t>(num_classes_));
        for (size_t i = old; i < class_names_.size(); ++i) {
            class_names_[i] = "cls" + std::to_string(i);
        }
    }

    VP_INFO(vp_utils::string_format(
        "[%s] YOLOv11 ONNX Runtime 就绪: provider=%s, dtype=%s, %dx%d, classes=%d, anchors=%d, layout=%s, input=%s, output=%s",
        node_name.c_str(), cuda_provider_ ? "CUDA" : "CPU",
        input_fp16_ ? "fp16" : "fp32", net_w_, net_h_,
        num_classes_, num_anchors_, channels_first_ ? "[1,C,N]" : "[1,N,C]",
        input_name_.c_str(), output_name_.c_str()));
}

void vp_yolo11_ort_node::describe_output(const std::vector<int64_t>& shape) {
    if (shape.size() != 3 || shape[0] != 1) {
        throw std::runtime_error("模型输出必须是 [1,C,N] 或 [1,N,C]，请导出不带 NMS 的 YOLO ONNX");
    }
    const int a = static_cast<int>(shape[1]);
    const int b = static_cast<int>(shape[2]);
    if (a <= 0 || b <= 0) {
        throw std::runtime_error("模型输出含动态维度，导出时请固定 imgsz 并去掉 NMS/end2end");
    }
    output_shape_ = {shape[0], shape[1], shape[2]};
    if (a >= 5 && a <= 4 + 256 && b > a) {
        channels_first_ = true;
        num_classes_ = a - 4;
        num_anchors_ = b;
    } else if (b >= 5 && b <= 4 + 256 && a > b) {
        channels_first_ = false;
        num_classes_ = b - 4;
        num_anchors_ = a;
    } else {
        throw std::runtime_error("无法识别 YOLO 输出布局 (期望 [1,84,8400])");
    }
    output_elements_ = static_cast<size_t>(a) * static_cast<size_t>(b);
}

float vp_yolo11_ort_node::at(const float* data, int channel, int anchor) const {
    if (channels_first_) {
        return data[static_cast<size_t>(channel) * num_anchors_ + anchor];
    }
    return data[static_cast<size_t>(anchor) * (4 + num_classes_) + channel];
}

void vp_yolo11_ort_node::letterbox_nchw(const cv::Mat& bgr, std::vector<float>& nchw,
                                        float& scale, float& pad_x, float& pad_y) const {
    // Ultralytics letterbox：等比缩放后居中，空白填 114。
    scale = std::min(static_cast<float>(net_w_) / bgr.cols,
                     static_cast<float>(net_h_) / bgr.rows);
    const int rw = std::max(1, static_cast<int>(std::round(bgr.cols * scale)));
    const int rh = std::max(1, static_cast<int>(std::round(bgr.rows * scale)));
    const int left = static_cast<int>(std::round((net_w_ - rw) * 0.5f - 0.1f));
    const int top = static_cast<int>(std::round((net_h_ - rh) * 0.5f - 0.1f));
    pad_x = static_cast<float>(left);
    pad_y = static_cast<float>(top);

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(rw, rh));
    cv::Mat canvas(net_h_, net_w_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(left, top, rw, rh)));

    cv::Mat rgb;
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
    cv::Mat f32;
    rgb.convertTo(f32, CV_32FC3, 1.0 / 255.0);

    // HWC -> NCHW
    std::vector<cv::Mat> chw(3);
    cv::split(f32, chw);
    nchw.resize(static_cast<size_t>(3) * net_w_ * net_h_);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(nchw.data() + static_cast<size_t>(c) * net_w_ * net_h_,
                    chw[c].ptr<float>(),
                    static_cast<size_t>(net_w_) * net_h_ * sizeof(float));
    }
}

void vp_yolo11_ort_node::decode(const float* data, int src_w, int src_h,
                                float scale, float pad_x, float pad_y,
                                std::vector<vp_objects::vp_detection>& out) const {
    float max_coord = 0.f;
    const int step = std::max(1, num_anchors_ / 64);
    for (int i = 0; i < num_anchors_; i += step) {
        max_coord = std::max(max_coord, std::max(std::fabs(at(data, 0, i)), std::fabs(at(data, 1, i))));
        max_coord = std::max(max_coord, std::max(std::fabs(at(data, 2, i)), std::fabs(at(data, 3, i))));
    }
    const bool normalized = max_coord <= 2.f;

    bool need_sigmoid = false;
    const int probe = std::min(num_anchors_, 32);
    for (int i = 0; i < probe && !need_sigmoid; ++i) {
        const float s = at(data, 4, i);
        if (s < -0.1f || s > 1.5f) need_sigmoid = true;
    }
    auto activate = [&](float v) {
        if (!need_sigmoid) return v;
        return 1.f / (1.f + std::exp(-v));
    };

    std::vector<Candidate> cands;
    cands.reserve(512);
    for (int i = 0; i < num_anchors_; ++i) {
        int best_cls = 0;
        float best = activate(at(data, 4, i));
        for (int c = 1; c < num_classes_; ++c) {
            const float s = activate(at(data, 4 + c, i));
            if (s > best) {
                best = s;
                best_cls = c;
            }
        }
        if (best < conf_threshold_) continue;

        float cx = at(data, 0, i);
        float cy = at(data, 1, i);
        float bw = at(data, 2, i);
        float bh = at(data, 3, i);
        if (normalized) {
            cx *= net_w_;
            cy *= net_h_;
            bw *= net_w_;
            bh *= net_h_;
        }
        Candidate item;
        item.x1 = (cx - bw * 0.5f - pad_x) / scale;
        item.y1 = (cy - bh * 0.5f - pad_y) / scale;
        item.x2 = (cx + bw * 0.5f - pad_x) / scale;
        item.y2 = (cy + bh * 0.5f - pad_y) / scale;
        item.score = best;
        item.cls = best_cls;
        cands.push_back(item);
    }

    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        return a.score > b.score;
    });
    std::vector<Candidate> kept;
    for (const auto& cand : cands) {
        bool drop = false;
        for (const auto& prev : kept) {
            if (prev.cls == cand.cls && iou(prev, cand) > nms_threshold_) {
                drop = true;
                break;
            }
        }
        if (!drop) kept.push_back(cand);
        if (kept.size() >= 128) break;
    }

    out.clear();
    out.reserve(kept.size());
    for (const auto& cand : kept) {
        const int x1 = std::clamp(static_cast<int>(std::floor(cand.x1)), 0, src_w - 1);
        const int y1 = std::clamp(static_cast<int>(std::floor(cand.y1)), 0, src_h - 1);
        const int x2 = std::clamp(static_cast<int>(std::ceil(cand.x2)), 0, src_w - 1);
        const int y2 = std::clamp(static_cast<int>(std::ceil(cand.y2)), 0, src_h - 1);
        if (x2 - x1 < 2 || y2 - y1 < 2) continue;
        vp_objects::vp_detection det;
        det.x = x1;
        det.y = y1;
        det.width = x2 - x1;
        det.height = y2 - y1;
        det.score = cand.score;
        det.class_id = cand.cls;
        if (cand.cls >= 0 && cand.cls < static_cast<int>(class_names_.size())) {
            det.label = class_names_[cand.cls];
        } else {
            det.label = "cls" + std::to_string(cand.cls);
        }
        out.push_back(std::move(det));
    }
}

#ifdef VP_GPU_PIPE
void vp_yolo11_ort_node::run_on_gpu(std::shared_ptr<vp_objects::vp_frame_meta> meta) {
    if (output_fp16_ || input_fp16_) {
        throw std::runtime_error("GPU 解码和 NMS 目前只支持 FP32 模型");
    }
    const int src_w = meta->gpu_nv12->width;
    const int src_h = meta->gpu_nv12->height;
    if (src_w < 2 || src_h < 2) {
        meta->detections.clear();
        return;
    }

    const size_t count = static_cast<size_t>(3) * net_w_ * net_h_;
    if (d_input_count_ != count) {
        if (d_input_) cudaFree(d_input_);
        d_input_ = nullptr;
        if (cudaMalloc(&d_input_, count * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("分配 GPU 输入失败");
        }
        d_input_count_ = count;
    }
    if (d_output_count_ != output_elements_) {
        if (d_output_) cudaFree(d_output_);
        d_output_ = nullptr;
        if (cudaMalloc(&d_output_, output_elements_ * sizeof(float)) != cudaSuccess) {
            d_output_count_ = 0;
            throw std::runtime_error("分配 GPU 输出失败");
        }
        d_output_count_ = output_elements_;
    }

    float scale = 1.f, pad_x = 0.f, pad_y = 0.f;
    vp_gpu::letterbox_nv12_to_nchw(*meta->gpu_nv12, d_input_, net_w_, net_h_, scale, pad_x, pad_y);

    Ort::MemoryInfo cuda_mem("Cuda", OrtDeviceAllocator, gpu_id_, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor(
        cuda_mem, d_input_, count * sizeof(float),
        input_shape_.data(), input_shape_.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);

    const float* device_out = nullptr;
    std::vector<Ort::Value> owned_outputs;
    if (!gpu_bind_disabled_) {
        try {
            Ort::Value output_tensor = Ort::Value::CreateTensor(
                cuda_mem, d_output_, output_elements_ * sizeof(float),
                output_shape_.data(), output_shape_.size(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            Ort::IoBinding binding(*session_);
            binding.BindInput(input_name_.c_str(), input_tensor);
            binding.BindOutput(output_name_.c_str(), output_tensor);
            session_->Run(Ort::RunOptions{nullptr}, binding);
            binding.SynchronizeOutputs();
            device_out = d_output_;
        } catch (const std::exception& e) {
            gpu_bind_disabled_ = true;
            device_out = nullptr;
            VP_WARN(vp_utils::string_format(
                "[%s] CUDA 输出绑定失败，改由运行时回传后再上传做 NMS: %s",
                node_name.c_str(), e.what()));
        }
    }
    if (!device_out) {
        const char* in_names[] = {input_name_.c_str()};
        const char* out_names[] = {output_name_.c_str()};
        owned_outputs = session_->Run(Ort::RunOptions{nullptr},
                                      in_names, &input_tensor, 1,
                                      out_names, 1);
        if (owned_outputs.empty() || !owned_outputs[0].IsTensor()) {
            throw std::runtime_error("ONNX Runtime 没有返回张量输出");
        }
        const auto* raw = owned_outputs[0].GetTensorRawData();
        const bool on_gpu = owned_outputs[0].GetTensorMemoryInfo().GetDeviceType() ==
                            OrtMemoryInfoDeviceType_GPU;
        if (on_gpu) {
            device_out = static_cast<const float*>(raw);
        } else {
            if (cudaMemcpy(d_output_, raw, output_elements_ * sizeof(float),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                throw std::runtime_error("上传检测输出失败");
            }
            device_out = d_output_;
            if (!gpu_host_output_warned_) {
                gpu_host_output_warned_ = true;
                VP_WARN(vp_utils::string_format(
                    "[%s] 推理输出在主机内存，已上传到 GPU 再做解码和 NMS",
                    node_name.c_str()));
            }
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        throw std::runtime_error("推理后同步 GPU 失败");
    }

    if (!gpu_nms_) gpu_nms_ = std::make_unique<vp_gpu::YoloCudaNms>();
    if (!gpu_post_logged_) {
        gpu_post_logged_ = true;
        VP_INFO(vp_utils::string_format(
            "[%s] 后处理在 CUDA: 解码 + 按类 NMS，只回传最终框",
            node_name.c_str()));
    }

    vp_gpu::YoloPostParams post;
    post.output = device_out;
    post.channels_first = channels_first_ ? 1 : 0;
    post.num_anchors = num_anchors_;
    post.num_classes = num_classes_;
    post.net_w = net_w_;
    post.net_h = net_h_;
    post.scale = scale;
    post.pad_x = pad_x;
    post.pad_y = pad_y;
    post.conf = conf_threshold_;
    post.nms = nms_threshold_;
    post.max_out = 128;
    post.gpu_id = gpu_id_;

    vp_gpu::YoloCand kept[128];
    const int found = gpu_nms_->decode_and_nms(post, kept);
    meta->detections.clear();
    meta->detections.reserve(static_cast<size_t>(found));
    for (int i = 0; i < found; ++i) {
        const auto& cand = kept[i];
        const int x1 = std::clamp(static_cast<int>(std::floor(cand.x1)), 0, src_w - 1);
        const int y1 = std::clamp(static_cast<int>(std::floor(cand.y1)), 0, src_h - 1);
        const int x2 = std::clamp(static_cast<int>(std::ceil(cand.x2)), 0, src_w - 1);
        const int y2 = std::clamp(static_cast<int>(std::ceil(cand.y2)), 0, src_h - 1);
        if (x2 - x1 < 2 || y2 - y1 < 2) continue;
        vp_objects::vp_detection det;
        det.x = x1;
        det.y = y1;
        det.width = x2 - x1;
        det.height = y2 - y1;
        det.score = cand.score;
        det.class_id = cand.cls;
        if (cand.cls >= 0 && cand.cls < static_cast<int>(class_names_.size())) {
            det.label = class_names_[cand.cls];
        } else {
            det.label = "cls" + std::to_string(cand.cls);
        }
        meta->detections.push_back(std::move(det));
    }
}
#endif

std::shared_ptr<vp_objects::vp_meta> vp_yolo11_ort_node::handle_frame_meta(
    std::shared_ptr<vp_objects::vp_frame_meta> meta) {
    std::shared_lock<std::shared_mutex> lock(infer_mutex_);
    try {
#ifdef VP_GPU_PIPE
        if (meta && meta->gpu_nv12 && cuda_provider_ && !input_fp16_) {
            run_on_gpu(meta);
            frames_.fetch_add(1);
            return meta;
        }
#endif
        if (!meta || meta->frame.empty() || meta->frame.type() != CV_8UC3) {
            throw std::runtime_error("需要非空的 CV_8UC3 BGR 帧");
        }

        std::vector<float> nchw;
        float scale = 1.f, pad_x = 0.f, pad_y = 0.f;
        letterbox_nchw(meta->frame, nchw, scale, pad_x, pad_y);

        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor{nullptr};
        if (input_fp16_) {
            input_f16_.resize(nchw.size());
            for (size_t i = 0; i < nchw.size(); ++i) {
                input_f16_[i] = f32_to_f16(nchw[i]);
            }
            input_tensor = Ort::Value::CreateTensor(
                mem_info, input_f16_.data(), input_f16_.size() * sizeof(uint16_t),
                input_shape_.data(), input_shape_.size(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
        } else {
            input_tensor = Ort::Value::CreateTensor<float>(
                mem_info, nchw.data(), nchw.size(),
                input_shape_.data(), input_shape_.size());
        }

        const char* in_names[] = {input_name_.c_str()};
        const char* out_names[] = {output_name_.c_str()};
        // CUDA EP 会自动把 CPU 输入张量上传到显存并把输出拷回内存。
        auto outputs = session_->Run(Ort::RunOptions{nullptr},
                                     in_names, &input_tensor, 1,
                                     out_names, 1);
        if (outputs.empty() || !outputs[0].IsTensor()) {
            throw std::runtime_error("ONNX Runtime 没有返回张量输出");
        }

        const float* data = nullptr;
        if (output_fp16_) {
            const auto* half = static_cast<const uint16_t*>(outputs[0].GetTensorRawData());
            output_f32_.resize(output_elements_);
            for (size_t i = 0; i < output_elements_; ++i) {
                output_f32_[i] = f16_to_f32(half[i]);
            }
            data = output_f32_.data();
        } else {
            data = outputs[0].GetTensorData<float>();
        }

        decode(data, meta->frame.cols, meta->frame.rows, scale, pad_x, pad_y,
               meta->detections);
        frames_.fetch_add(1);
        VP_DEBUG(vp_utils::string_format("[%s] frame=%d detections=%zu",
                                         node_name.c_str(), meta->frame_index,
                                         meta->detections.size()));
    } catch (const std::exception& e) {
        errors_.fetch_add(1);
        if (errors_.load() <= 3) {
            VP_ERROR(vp_utils::string_format("[%s] 推理失败: %s",
                                             node_name.c_str(), e.what()));
        }
        meta->detections.clear();
    }
    return meta;
}

}
