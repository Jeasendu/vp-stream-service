

#include <chrono>
#include <thread>

#include <opencv2/core/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "vp_rtmp_src_node.h"
#include "../utils/vp_utils.h"
#ifdef VP_GPU_PIPE
#include <gst/app/gstappsink.h>
#include <gst/cuda/gstcuda.h>
#include <gst/video/video.h>
#include <cuda_runtime.h>
#include "../gpu/vp_cuda_nv12.h"
#endif

namespace vp_nodes {
        
    vp_rtmp_src_node::vp_rtmp_src_node(std::string node_name, 
                                        int channel_index, 
                                        std::string rtmp_url, 
                                        float resize_ratio,
                                        std::string gst_decoder_name,
                                        int skip_interval): 
                                        vp_src_node(node_name, channel_index, resize_ratio),
                                        rtmp_url(rtmp_url), gst_decoder_name(gst_decoder_name), skip_interval(skip_interval) {
        assert(skip_interval >= 0 && skip_interval <= 9);
#ifdef VP_GPU_PIPE
        if (gst_decoder_name.find("nvh264dec") != std::string::npos) {
            this->gst_template =
                "rtmpsrc location=" + rtmp_url +
                " do-timestamp=true ! flvdemux ! queue ! h264parse ! nvh264dec ! "
                "video/x-raw(memory:CUDAMemory),format=NV12 ! "
                "appsink name=vp_gpu_src drop=true max-buffers=1 sync=false";
        } else
#endif
        this->gst_template = vp_utils::string_format(this->gst_template, rtmp_url.c_str(), gst_decoder_name.c_str());
        VP_INFO(vp_utils::string_format("[%s] [%s]", node_name.c_str(), gst_template.c_str()));
        this->initialized();
    }
    
    vp_rtmp_src_node::~vp_rtmp_src_node() {
        deinitialized();
        if (rtmp_capture.isOpened()) {
            rtmp_capture.release();
        }
    }
    
    // define how to read video from rtmp stream, create frame meta etc.
    // please refer to the implementation of vp_node::handle_run.
#ifdef VP_GPU_PIPE
    void vp_rtmp_src_node::handle_run_gpu() {
        if (gst_decoder_name.find("nvh264dec") == std::string::npos) {
            return;
        }
        gst_cuda_memory_init_once();
        int skip = 0;
        while (alive) {
            gate.knock();
            GError* error = nullptr;
            GstElement* pipeline = gst_parse_launch(gst_template.c_str(), &error);
            if (!pipeline) {
                VP_WARN(std::string("[") + node_name + "] GPU 拉流失败: " +
                        (error ? error->message : "parse"));
                if (error) g_error_free(error);
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                continue;
            }
            GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "vp_gpu_src");
            gst_element_set_state(pipeline, GST_STATE_PLAYING);
            VP_INFO(std::string("[") + node_name + "] GPU NVDEC 拉流");
            bool opened = false;
            while (alive) {
                gate.knock();
                GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 500 * GST_MSECOND);
                if (!sample) {
                    GstBus* bus = gst_element_get_bus(pipeline);
                    GstMessage* msg = gst_bus_pop_filtered(bus, (GstMessageType)(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
                    if (msg) {
                        if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
                            GError* err = nullptr;
                            gst_message_parse_error(msg, &err, nullptr);
                            VP_WARN(std::string("[") + node_name + "] GPU 拉流中断: " +
                                    (err ? err->message : ""));
                            if (err) g_error_free(err);
                        }
                        gst_message_unref(msg);
                        gst_object_unref(bus);
                        break;
                    }
                    gst_object_unref(bus);
                    continue;
                }
                GstCaps* caps = gst_sample_get_caps(sample);
                GstVideoInfo info;
                if (!gst_video_info_from_caps(&info, caps)) {
                    gst_sample_unref(sample);
                    continue;
                }
                const int width = GST_VIDEO_INFO_WIDTH(&info);
                const int height = GST_VIDEO_INFO_HEIGHT(&info);
                int fps = 25;
                if (GST_VIDEO_INFO_FPS_D(&info) > 0 && GST_VIDEO_INFO_FPS_N(&info) > 0) {
                    fps = (GST_VIDEO_INFO_FPS_N(&info) + GST_VIDEO_INFO_FPS_D(&info) / 2) /
                          GST_VIDEO_INFO_FPS_D(&info);
                }
                if (fps <= 0) fps = 25;
                GstBuffer* buffer = gst_sample_get_buffer(sample);
                GstVideoFrame vframe;
                if (!gst_video_frame_map(&vframe, &info, buffer,
                                         (GstMapFlags)(GST_MAP_READ | GST_MAP_CUDA))) {
                    gst_sample_unref(sample);
                    VP_WARN(std::string("[") + node_name + "] 映射 CUDA 帧失败");
                    continue;
                }
                GstMemory* raw_mem = gst_buffer_peek_memory(buffer, 0);
                auto nv12 = std::make_shared<vp_gpu::Nv12Frame>(width, height);
                if (gst_is_cuda_memory(raw_mem)) {
                    gst_cuda_context_push(GST_CUDA_MEMORY_CAST(raw_mem)->context);
                }
                nv12->copy_from_device(vframe.data[0], vframe.info.stride[0],
                                       vframe.data[1], vframe.info.stride[1]);
                if (frame_index == 1) {
                    auto* yptr = static_cast<unsigned char*>(vframe.data[0]);
                    unsigned char tmp[32];
                    auto peek = [&](const void* p, const char* tag) {
                        const cudaError_t err = cudaMemcpy(tmp, p, sizeof(tmp), cudaMemcpyDeviceToHost);
                        int sum = 0;
                        for (unsigned char b : tmp) sum += b;
                        VP_INFO(vp_utils::string_format(
                            "[gpu-src] %s err=%d sum=%d b0=%d", tag, static_cast<int>(err), sum, tmp[0]));
                    };
                    peek(yptr + static_cast<size_t>(vframe.info.stride[0]) * 400, "Yrow400");
                    peek(vframe.data[1] + static_cast<size_t>(vframe.info.stride[1]) * 200, "UVrow200");
                }
                if (gst_is_cuda_memory(raw_mem)) {
                    gst_cuda_context_pop(nullptr);
                }
                gst_video_frame_unmap(&vframe);
                gst_sample_unref(sample);

                if (!opened) {
                    original_fps = fps;
                    original_width = width;
                    original_height = height;
                    vp_stream_info stream_info {channel_index, original_fps, original_width, original_height, to_string()};
                    invoke_stream_info_hooker(node_name, stream_info);
                    opened = true;
                }
                if (skip < skip_interval) {
                    skip++;
                    continue;
                }
                skip = 0;
                frame_index++;
                auto out_meta = std::make_shared<vp_objects::vp_frame_meta>(
                    frame_index, channel_index, width, height, fps / (skip_interval + 1));
                out_meta->gpu_nv12 = nv12;
                out_queue.push(out_meta);
                if (meta_handled_hooker) {
                    meta_handled_hooker(node_name, out_queue.size(), out_meta);
                }
                out_queue_semaphore.signal();
            }
            gst_element_set_state(pipeline, GST_STATE_NULL);
            gst_element_get_state(pipeline, nullptr, nullptr, GST_CLOCK_TIME_NONE);
            if (sink) gst_object_unref(sink);
            gst_object_unref(pipeline);
            if (alive) {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
        }
        out_queue.push(nullptr);
        out_queue_semaphore.signal();
    }
#endif

    void vp_rtmp_src_node::handle_run() {
#ifdef VP_GPU_PIPE
        if (gst_decoder_name.find("nvh264dec") != std::string::npos) {
            handle_run_gpu();
            return;
        }
#endif
        cv::Mat frame;
        int video_width = 0;
        int video_height = 0;
        int fps = 0;
        int skip = 0;
        while(alive) {
            // check if need work
            gate.knock();
            
            // try to open capture
            if (!rtmp_capture.isOpened()) {
                video_width = video_height = fps = 0;
                original_width = original_height = original_fps = 0;
                if (!rtmp_capture.open(this->gst_template, cv::CAP_GSTREAMER)) {
                    VP_WARN(vp_utils::string_format("[%s] open rtmp failed, try again...", node_name.c_str()));
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    continue;
                }
            }

            // video properties
            if (video_width == 0 || video_height == 0 || fps == 0) {
                video_width = rtmp_capture.get(cv::CAP_PROP_FRAME_WIDTH);
                video_height = rtmp_capture.get(cv::CAP_PROP_FRAME_HEIGHT);
                fps = rtmp_capture.get(cv::CAP_PROP_FPS);
                // 直播 RTMP 经常查不到 fps，写成 0 会导致后面 VideoWriter 推流失败
                if (fps <= 0) {
                    fps = 25;
                }

                original_fps = fps;
                original_width = video_width;
                original_height = video_height;

                // set true fps because skip some frames
                fps = fps / (skip_interval + 1);
            }
            // stream_info_hooker activated if need
            vp_stream_info stream_info {channel_index, original_fps, original_width, original_height, to_string()};
            invoke_stream_info_hooker(node_name, stream_info);

            rtmp_capture >> frame;
            if(frame.empty()) {
                VP_WARN(vp_utils::string_format("[%s] reading frame empty, total frame==>%d", node_name.c_str(), frame_index));
                continue;
            }

            // need skip
            if (skip < skip_interval) {
                skip++;
                continue;
            }
            skip = 0;

            cv::Mat resize_frame;
            if (this->resize_ratio != 1.0f) {                 
                cv::resize(frame, resize_frame, cv::Size(), resize_ratio, resize_ratio);
            }
            else {
                resize_frame = frame.clone(); // clone!;
            }
            // set true size because resize
            video_width = resize_frame.cols;
            video_height = resize_frame.rows;
            
            this->frame_index++;
            // create frame meta
            auto out_meta = 
                std::make_shared<vp_objects::vp_frame_meta>(resize_frame, this->frame_index, this->channel_index, video_width, video_height, fps);

            if (out_meta != nullptr) {
                this->out_queue.push(out_meta);
                
                // handled hooker activated if need
                if (this->meta_handled_hooker) {
                    meta_handled_hooker(node_name, out_queue.size(), out_meta);
                }

                // important! notify consumer of out_queue in case it is waiting.
                this->out_queue_semaphore.signal();
                VP_DEBUG(vp_utils::string_format("[%s] after handling meta, out_queue.size()==>%d", node_name.c_str(), out_queue.size()));
            }  
        }

        // send dead flag for dispatch_thread
        this->out_queue.push(nullptr);
        this->out_queue_semaphore.signal();    
    }

    // return stream url
    std::string vp_rtmp_src_node::to_string() {
        return rtmp_url;
    }
}