#pragma once

#include <mutex>
#include <string>

#include <opencv2/core.hpp>
#ifdef VP_HAVE_OPENCV_FREETYPE
#include <opencv2/freetype.hpp>
#endif

namespace vp_draw {

    /**
     * 中文/UTF-8 OSD 文字。
     * 优先 OpenCV freetype + CJK 字体（VP_CJK_FONT 或常见系统路径）；
     * 无 freetype 时仅适合 ASCII；OSD 应由调用方改用英文标签。
     */
    class CjkText {
    public:
        static CjkText& instance();

        void set_font_path(const std::string& path);
        bool ready() const;

        // 在 BGR 图上画文字（含底色条），返回文字区域
        cv::Rect put(cv::Mat& bgr,
                     const std::string& utf8_text,
                     cv::Point org,
                     const cv::Scalar& fg,
                     const cv::Scalar& bg,
                     int thickness = 1,
                     double font_height = 22.0) const;

        cv::Size measure(const std::string& utf8_text, double font_height = 22.0) const;

    private:
        CjkText();
        bool try_load_font(const std::string& path);

        mutable std::mutex mutex_;
        std::string font_path_;
        bool ready_ = false;
#ifdef VP_HAVE_OPENCV_FREETYPE
        cv::Ptr<cv::freetype::FreeType2> ft2_;
#endif
    };

}
