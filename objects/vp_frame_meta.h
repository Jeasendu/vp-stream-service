#pragma once

#include <map>
#include <memory>
#include <vector>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/videoio.hpp>

#include "vp_meta.h"
#include "vp_detection.h"

#ifdef VP_GPU_PIPE
namespace vp_gpu {
class Nv12Frame;
}
#endif

namespace vp_objects {
    // frame meta, which contains frame-related data. it is kind of important meta in pipeline.
    // frame meta are independent and don't know about each other, neither its previous frames nor next frames.
    class vp_frame_meta: public vp_meta {
    private:
        /* data */
    public:
        vp_frame_meta(cv::Mat frame, int frame_index = -1, int channel_index = -1, int original_width = 0, int original_height = 0, int fps = 0);
#ifdef VP_GPU_PIPE
        // 帧在显存里，frame 可以是空的。
        vp_frame_meta(int frame_index, int channel_index, int original_width, int original_height, int fps);
#endif
        ~vp_frame_meta();

        // define copy constructor since we need deep copy operation.
        vp_frame_meta(const vp_frame_meta& meta);

        // frame the meta belongs to, filled by src nodes.
        int frame_index;

        // fps for current video.
        int fps;

        // orignal frame width, fiiled by src nodes.
        int original_width;
        // original frame height, filled by src nodes.
        int original_height;

        // image data the meta holds, filled by src nodes.
        // deep copy needed here for this member.
        cv::Mat frame;

        // osd image data the meta holds, filled by custom nodes which draw on the frame (if exists).
        // des nodes push it instead of `frame` when it is not empty and their `osd` option is on.
        // deep copy needed here for this member.
        cv::Mat osd_frame;

        // 检测结果：推理填充，跟踪补 track_id，画图 / 事件出口消费。
        std::vector<vp_detection> detections;
        std::map<std::string, int> class_counts;

#ifdef VP_GPU_PIPE
        // 解码后的 NV12，一直留在显存。画框直接改这块缓冲。
        std::shared_ptr<vp_gpu::Nv12Frame> gpu_nv12;
        bool gpu_osd = false;
#endif

        // copy myself
        virtual std::shared_ptr<vp_meta> clone() override;
    };

}
