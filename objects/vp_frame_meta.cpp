#include <iterator>

#include "vp_frame_meta.h"
#ifdef VP_GPU_PIPE
#include "../gpu/vp_cuda_nv12.h"
#endif

namespace vp_objects {
        
    vp_frame_meta::vp_frame_meta(cv::Mat frame, int frame_index, int channel_index, int original_width, int original_height, int fps): 
        vp_meta(vp_meta_type::FRAME, channel_index), 
        frame_index(frame_index), 
        original_width(original_width),
        original_height(original_height),
        fps(fps),
        frame(frame) {
            assert(!frame.empty());
    }

#ifdef VP_GPU_PIPE
    vp_frame_meta::vp_frame_meta(int frame_index, int channel_index, int original_width, int original_height, int fps):
        vp_meta(vp_meta_type::FRAME, channel_index),
        frame_index(frame_index),
        original_width(original_width),
        original_height(original_height),
        fps(fps) {
    }
#endif
    
    // copy constructor of vp_frame_meta would NOT be called at most time.
    // deep copy is used when a frame must be owned by more than one downstream branch.
    // in fact, all kinds of meta would NOT be copyed in its lifecycle, we just pass them by poniter most time.
    vp_frame_meta::vp_frame_meta(const vp_frame_meta& meta): 
        vp_meta(meta),
        frame_index(meta.frame_index),
        original_width(meta.original_width),
        original_height(meta.original_height),
        fps(meta.fps),
        detections(meta.detections),
        class_counts(meta.class_counts) {
            // deep copy frame data
            this->frame = meta.frame.clone();
            this->osd_frame = meta.osd_frame.clone();
#ifdef VP_GPU_PIPE
            if (meta.gpu_nv12) {
                this->gpu_nv12 = meta.gpu_nv12->clone();
            }
            this->gpu_osd = meta.gpu_osd;
#endif
    }
    
    vp_frame_meta::~vp_frame_meta() {

    }

    std::shared_ptr<vp_meta> vp_frame_meta::clone() {
        // just call copy constructor and return new pointer
        return std::make_shared<vp_frame_meta>(*this);
    }
}
