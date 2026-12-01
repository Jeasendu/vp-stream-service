#pragma once

#include <string>

namespace vp_objects {
    // 单个检测框：推理写几何/类别，跟踪补 track_id，可选 geo，画图/事件出口消费。
    struct vp_detection {
        int x = 0;
        int y = 0;
        int width = 0;
        int height = 0;
        float score = 0.f;
        int class_id = 0;
        std::string label;

        int track_id = -1;       // 质心跟踪 ID；-1=未跟踪
        bool geo_valid = false;  // 地理投影是否有效
        double latitude = 0.0;
        double longitude = 0.0;
    };
}
