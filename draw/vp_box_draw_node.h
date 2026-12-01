#pragma once

#include <string>

#include <opencv2/core.hpp>

#include "../nodes/vp_node.h"
#include "../objects/vp_detection.h"

namespace vp_nodes {
    /**
     * OSD 画框节点：把 detections 画到 osd_frame（CPU）或 GPU NV12。
     * 标签优先用 detection 上的中文类别名（CjkText）；无 freetype 时改画英文 cls{id}。
     * 注意：CPU 路径会 clone 全帧，多路时成本较高。
     */
    class vp_box_draw_node final : public vp_node {
    public:
        explicit vp_box_draw_node(const std::string& node_name,
                                 float font_scale = 0.55f,
                                 int thickness = 2);
        ~vp_box_draw_node() override;

    protected:
        std::shared_ptr<vp_objects::vp_meta> handle_frame_meta(
            std::shared_ptr<vp_objects::vp_frame_meta> meta) override;

    private:
        static cv::Scalar color_for_class(int class_id);
        static std::string make_label(const vp_objects::vp_detection& det);
        void draw_cpu(std::shared_ptr<vp_objects::vp_frame_meta> meta);
#ifdef VP_GPU_PIPE
        void draw_gpu(std::shared_ptr<vp_objects::vp_frame_meta> meta);
#endif

        float font_scale_ = 0.55f;
        int thickness_ = 2;
        double cjk_height_ = 22.0;
    };
}
