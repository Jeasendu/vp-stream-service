
#include <assert.h>
#include <cstdio>
#include <vector>
#include "vp_rtmp_des_node.h"
#include "../utils/vp_utils.h"
#ifdef VP_GPU_PIPE
#include <cuda_runtime.h>
#include <gst/app/gstappsrc.h>
#include <gst/cuda/gstcuda.h>
#include <gst/video/video.h>
#include "../gpu/vp_cuda_nv12.h"
#endif

namespace vp_nodes {

#ifdef VP_GPU_PIPE
struct GpuRtmpPush {
    GstElement* pipeline = nullptr;
    GstElement* appsrc = nullptr;
    GstCudaContext* context = nullptr;
    GstCudaAllocator* allocator = nullptr;
    int width = 0;
    int height = 0;

    ~GpuRtmpPush() { close(); }

    void close() {
        if (pipeline) {
            // 必须等 NULL 完成再 unref，否则 NVENC/rtmpsink 工作线程还在跑会 segfault
            gst_element_set_state(pipeline, GST_STATE_NULL);
            gst_element_get_state(pipeline, nullptr, nullptr, GST_CLOCK_TIME_NONE);
            gst_object_unref(pipeline);
            pipeline = nullptr;
            appsrc = nullptr;
        }
        if (allocator) {
            gst_object_unref(allocator);
            allocator = nullptr;
        }
        if (context) {
            gst_object_unref(context);
            context = nullptr;
        }
        width = 0;
        height = 0;
    }

    bool open(const std::string& launch, int w, int h, int fps) {
        close();
        gst_cuda_memory_init_once();
        context = gst_cuda_context_new(0);
        allocator = GST_CUDA_ALLOCATOR(gst_allocator_find(GST_CUDA_MEMORY_TYPE_NAME));
        if (!context || !allocator) {
            close();
            return false;
        }
        GError* error = nullptr;
        pipeline = gst_parse_launch(launch.c_str(), &error);
        if (!pipeline) {
            if (error) g_error_free(error);
            close();
            return false;
        }
        appsrc = gst_bin_get_by_name(GST_BIN(pipeline), "vp_gpu_push");
        GstCaps* caps = gst_caps_new_simple(
            "video/x-raw",
            "format", G_TYPE_STRING, "NV12",
            "width", G_TYPE_INT, w,
            "height", G_TYPE_INT, h,
            "framerate", GST_TYPE_FRACTION, fps > 0 ? fps : 25, 1,
            nullptr);
        gst_caps_set_features(caps, 0, gst_caps_features_new(GST_CAPS_FEATURE_MEMORY_CUDA_MEMORY, nullptr));
        gst_app_src_set_caps(GST_APP_SRC(appsrc), caps);
        gst_caps_unref(caps);
        gst_element_set_state(pipeline, GST_STATE_PLAYING);
        width = w;
        height = h;
        return true;
    }

    bool write(const vp_gpu::Nv12Frame& frame, int fps, int index) {
        if (!pipeline || frame.width != width || frame.height != height) return false;
        GstVideoInfo info;
        gst_video_info_set_format(&info, GST_VIDEO_FORMAT_NV12, frame.width, frame.height);
        GstMemory* mem = gst_cuda_allocator_alloc(allocator, context, nullptr, &info);
        if (!mem) return false;
        // 分配器会把行距对齐到 CUDA pitch。必须按这块显存自己的 stride/offset 写，
        // 否则编码器用真实 pitch 去读，色度会周期性落到空白上，画面出现绿色横线。
        GstCudaMemory* cmem = GST_CUDA_MEMORY_CAST(mem);
        GstMapInfo map;
        if (!gst_memory_map(mem, &map, (GstMapFlags)(GST_MAP_WRITE | GST_MAP_CUDA))) {
            gst_memory_unref(mem);
            return false;
        }
        auto* base = static_cast<unsigned char*>(map.data);
        const cudaError_t y_copy = cudaMemcpy2D(
            base + cmem->info.offset[0], cmem->info.stride[0], frame.y, frame.pitch_y,
            frame.width, frame.height, cudaMemcpyDeviceToDevice);
        const cudaError_t uv_copy = cudaMemcpy2D(
            base + cmem->info.offset[1], cmem->info.stride[1], frame.uv, frame.pitch_uv,
            frame.width, frame.height / 2, cudaMemcpyDeviceToDevice);
        gst_memory_unmap(mem, &map);
        if (y_copy != cudaSuccess || uv_copy != cudaSuccess) {
            gst_memory_unref(mem);
            return false;
        }
        GstBuffer* buffer = gst_buffer_new();
        gst_buffer_append_memory(buffer, mem);
        gsize offsets[GST_VIDEO_MAX_PLANES] = {
            cmem->info.offset[0], cmem->info.offset[1], 0, 0};
        gint strides[GST_VIDEO_MAX_PLANES] = {
            cmem->info.stride[0], cmem->info.stride[1], 0, 0};
        gst_buffer_add_video_meta_full(buffer, GST_VIDEO_FRAME_FLAG_NONE,
            GST_VIDEO_FORMAT_NV12, frame.width, frame.height, 2, offsets, strides);
        if (index == 20) {
            const size_t y_bytes = static_cast<size_t>(frame.width) * frame.height;
            std::vector<unsigned char> host(y_bytes + y_bytes / 2);
            cudaMemcpy2D(host.data(), frame.width, frame.y, frame.pitch_y,
                         frame.width, frame.height, cudaMemcpyDeviceToHost);
            cudaMemcpy2D(host.data() + y_bytes, frame.width, frame.uv, frame.pitch_uv,
                         frame.width, frame.height / 2, cudaMemcpyDeviceToHost);
            if (FILE* f = std::fopen("/tmp/vp_src.nv12", "wb")) {
                std::fwrite(host.data(), 1, host.size(), f);
                std::fclose(f);
            }
            cudaMemcpy2D(host.data(), frame.width, base + cmem->info.offset[0], cmem->info.stride[0],
                         frame.width, frame.height, cudaMemcpyDeviceToHost);
            cudaMemcpy2D(host.data() + y_bytes, frame.width, base + cmem->info.offset[1],
                         cmem->info.stride[1], frame.width, frame.height / 2,
                         cudaMemcpyDeviceToHost);
            if (FILE* f = std::fopen("/tmp/vp_dst.nv12", "wb")) {
                std::fwrite(host.data(), 1, host.size(), f);
                std::fclose(f);
            }
            VP_INFO(vp_utils::string_format(
                "[gpu-push] %dx%d src_pitch=%u/%u dst_pitch=%d uv_off=%u",
                frame.width, frame.height,
                static_cast<unsigned>(frame.pitch_y), static_cast<unsigned>(frame.pitch_uv),
                cmem->info.stride[0], static_cast<unsigned>(cmem->info.offset[1])));
        }
        const int use_fps = fps > 0 ? fps : 25;
        GST_BUFFER_PTS(buffer) = gst_util_uint64_scale(index, GST_SECOND, use_fps);
        GST_BUFFER_DURATION(buffer) = gst_util_uint64_scale(1, GST_SECOND, use_fps);
        return gst_app_src_push_buffer(GST_APP_SRC(appsrc), buffer) == GST_FLOW_OK;
    }
};
#endif

    vp_rtmp_des_node::vp_rtmp_des_node(std::string node_name, 
                                        int channel_index, 
                                        std::string rtmp_url, 
                                        vp_objects::vp_size resolution_w_h, 
                                        int bitrate,
                                        bool osd,
                                        std::string gst_encoder_name):
                                        vp_des_node(node_name, channel_index),
                                        rtmp_url(rtmp_url),
                                        resolution_w_h(resolution_w_h),
                                        bitrate(bitrate),
                                        osd(osd),
                                        gst_encoder_name(gst_encoder_name) {
        // append channel_index to the end of rtmp_url.
        // if original rtmp_url is rtmp://192.168.77.105/live/10000 and channel_index is 10
        // then the modified rtmp_url is rtmp://192.168.77.105/live/10000_10
        this->rtmp_url = this->rtmp_url + "_" + std::to_string(channel_index);
        this->gst_template = vp_utils::string_format(this->gst_template, gst_encoder_name.c_str(), bitrate, this->rtmp_url.c_str());
        VP_INFO(vp_utils::string_format("[%s] [%s]", node_name.c_str(), gst_template.c_str()));
        this->initialized();
    }
    
    vp_rtmp_des_node::~vp_rtmp_des_node() {
        deinitialized();
#ifdef VP_GPU_PIPE
        if (gpu_push_) {
            gpu_push_->close();
            gpu_push_.reset();
        }
#endif
        if (rtmp_writer.isOpened()) {
            rtmp_writer.release();
        }
    }

    // re-implementation, return nullptr.
    std::shared_ptr<vp_objects::vp_meta> 
        vp_rtmp_des_node::handle_frame_meta(std::shared_ptr<vp_objects::vp_frame_meta> meta) {
            VP_DEBUG(vp_utils::string_format("[%s] received frame meta, channel_index=>%d, frame_index=>%d", node_name.c_str(), meta->channel_index, meta->frame_index));

#ifdef VP_GPU_PIPE
            if (meta->gpu_nv12 && gst_encoder_name.find("nvh264enc") != std::string::npos) {
                if (!gpu_push_) gpu_push_ = std::make_unique<GpuRtmpPush>();
                if (!gpu_push_->pipeline ||
                    gpu_push_->width != meta->gpu_nv12->width ||
                    gpu_push_->height != meta->gpu_nv12->height) {
                    const std::string launch =
                        "appsrc name=vp_gpu_push is-live=true format=time do-timestamp=true ! " +
                        gst_encoder_name + " bitrate=" + std::to_string(bitrate) +
                        " ! h264parse ! flvmux streamable=true ! rtmpsink location=" + rtmp_url + " sync=false";
                    if (!gpu_push_->open(launch, meta->gpu_nv12->width, meta->gpu_nv12->height, meta->fps)) {
                        VP_ERROR(std::string("[") + node_name + "] GPU 推流打开失败");
                        return vp_des_node::handle_frame_meta(meta);
                    }
                    VP_INFO(std::string("[") + node_name + "] GPU NVENC 推流 " + launch);
                }
                if (!gpu_push_->write(*meta->gpu_nv12, meta->fps, meta->frame_index)) {
                    VP_WARN(std::string("[") + node_name + "] GPU 推流写帧失败");
                }
                return vp_des_node::handle_frame_meta(meta);
            }
#endif
            
            cv::Mat resize_frame;
            if (this->resolution_w_h.width != 0 && this->resolution_w_h.height != 0) {                 
                cv::resize((osd && !meta->osd_frame.empty()) ? meta->osd_frame : meta->frame, resize_frame, cv::Size(resolution_w_h.width, resolution_w_h.height));
            }
            else {
                resize_frame = (osd && !meta->osd_frame.empty()) ? meta->osd_frame : meta->frame;
            }

            if (!rtmp_writer.isOpened()) {
                const double fps = meta->fps > 0 ? meta->fps : 25.0;
                if (!rtmp_writer.open(this->gst_template, cv::CAP_GSTREAMER, 0, fps,
                                      {resize_frame.cols, resize_frame.rows})) {
                    VP_ERROR(vp_utils::string_format("[%s] open rtmp writer failed: %s",
                                                     node_name.c_str(), gst_template.c_str()));
                    return vp_des_node::handle_frame_meta(meta);
                }
            }

            rtmp_writer.write(resize_frame);

            // for general works defined in base class
            return vp_des_node::handle_frame_meta(meta);
    }

    // re-implementation, return nullptr.
    std::shared_ptr<vp_objects::vp_meta> 
        vp_rtmp_des_node::handle_control_meta(std::shared_ptr<vp_objects::vp_control_meta> meta) {
            // for general works defined in base class
            return vp_des_node::handle_control_meta(meta);
    }

    std::string vp_rtmp_des_node::to_string() {
        // just return rtmp url
        return rtmp_url;
    }
}