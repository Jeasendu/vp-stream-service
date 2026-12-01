#include "vp_cjk_text.h"

#include <cstdlib>
#include <vector>

#include <opencv2/imgproc.hpp>
#ifdef VP_HAVE_OPENCV_FREETYPE
#include <opencv2/freetype.hpp>
#endif

#include "../utils/logger/vp_logger.h"

namespace vp_draw {
namespace {

bool contains_non_ascii(const std::string& s) {
    for (unsigned char c : s) {
        if (c >= 0x80) return true;
    }
    return false;
}

const std::vector<std::string>& default_font_candidates() {
    static const std::vector<std::string> kFonts = {
        "./fonts/NotoSansCJK-Regular.ttc",
        "./fonts/SourceHanSansSC-Regular.otf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    };
    return kFonts;
}

}  // namespace

CjkText& CjkText::instance() {
    static CjkText t;
    return t;
}

CjkText::CjkText() {
    if (const char* env = std::getenv("VP_CJK_FONT")) {
        if (env[0] && try_load_font(env)) return;
    }
    for (const auto& p : default_font_candidates()) {
        if (try_load_font(p)) return;
    }
#ifdef VP_HAVE_OPENCV_FREETYPE
    VP_WARN("[cjk] 未找到 CJK 字体，OSD 标签改用英文 cls{id}。"
            " 可设置 VP_CJK_FONT=/path/to/NotoSansCJK.ttc");
#else
    VP_WARN("[cjk] 本构建无 OpenCV freetype，OSD 标签改用英文 cls{id}。"
            " 若需中文请重编带 opencv_freetype 的 OpenCV。");
#endif
}

bool CjkText::try_load_font(const std::string& path) {
#ifdef VP_HAVE_OPENCV_FREETYPE
    try {
        auto ft = cv::freetype::createFreeType2();
        ft->loadFontData(path, 0);
        ft2_ = ft;
        font_path_ = path;
        ready_ = true;
        VP_INFO("[cjk] font=" + path);
        return true;
    } catch (...) {
        return false;
    }
#else
    (void)path;
    return false;
#endif
}

void CjkText::set_font_path(const std::string& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    try_load_font(path);
}

bool CjkText::ready() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ready_;
}

cv::Size CjkText::measure(const std::string& utf8_text, double font_height) const {
    std::lock_guard<std::mutex> lock(mutex_);
#ifdef VP_HAVE_OPENCV_FREETYPE
    if (ready_ && ft2_ && contains_non_ascii(utf8_text)) {
        int baseline = 0;
        return ft2_->getTextSize(utf8_text, static_cast<int>(font_height), -1, &baseline);
    }
#endif
    int baseline = 0;
    return cv::getTextSize(utf8_text, cv::FONT_HERSHEY_SIMPLEX,
                           font_height / 30.0, 1, &baseline);
}

cv::Rect CjkText::put(cv::Mat& bgr,
                      const std::string& utf8_text,
                      cv::Point org,
                      const cv::Scalar& fg,
                      const cv::Scalar& bg,
                      int thickness,
                      double font_height) const {
    if (utf8_text.empty() || bgr.empty()) return {};
    std::lock_guard<std::mutex> lock(mutex_);

#ifdef VP_HAVE_OPENCV_FREETYPE
    if (ready_ && ft2_ && contains_non_ascii(utf8_text)) {
        int baseline = 0;
        const cv::Size ts =
            ft2_->getTextSize(utf8_text, static_cast<int>(font_height), -1, &baseline);
        const int pad = 2;
        const int x1 = std::max(0, org.x);
        const int y1 = std::max(0, org.y - ts.height - pad);
        const int x2 = std::min(bgr.cols - 1, x1 + ts.width + pad * 2);
        const int y2 = std::min(bgr.rows - 1, org.y + baseline + pad);
        if (x2 > x1 && y2 > y1) {
            cv::rectangle(bgr, cv::Point(x1, y1), cv::Point(x2, y2), bg, cv::FILLED);
        }
        ft2_->putText(bgr, utf8_text, cv::Point(x1 + pad, org.y),
                      static_cast<int>(font_height), fg, thickness, cv::LINE_AA, true);
        return cv::Rect(x1, y1, std::max(0, x2 - x1), std::max(0, y2 - y1));
    }
#endif

    // ASCII / 无 freetype：非 ASCII 抽成可打印字符，避免 Hershey 乱码
    std::string ascii;
    ascii.reserve(utf8_text.size());
    for (unsigned char c : utf8_text) {
        if (c >= 0x20 && c < 0x7f) ascii.push_back(static_cast<char>(c));
        else if (c == '\t' || c == ' ') ascii.push_back(' ');
    }
    // 压缩连续空白
    std::string cleaned;
    cleaned.reserve(ascii.size());
    bool prev_space = false;
    for (char c : ascii) {
        const bool sp = (c == ' ');
        if (sp && prev_space) continue;
        cleaned.push_back(c);
        prev_space = sp;
    }
    while (!cleaned.empty() && cleaned.front() == ' ') cleaned.erase(cleaned.begin());
    while (!cleaned.empty() && cleaned.back() == ' ') cleaned.pop_back();
    if (cleaned.empty()) cleaned = "?";

    int baseline = 0;
    const double scale = font_height / 30.0;
    const cv::Size ts =
        cv::getTextSize(cleaned, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, &baseline);
    const int x1 = std::max(0, org.x);
    const int y1 = std::max(0, org.y - ts.height - 2);
    cv::rectangle(bgr, cv::Point(x1, y1),
                  cv::Point(x1 + ts.width + 2, org.y + baseline), bg, cv::FILLED);
    cv::putText(bgr, cleaned, cv::Point(x1, org.y),
                cv::FONT_HERSHEY_SIMPLEX, scale, fg, thickness, cv::LINE_AA);
    return cv::Rect(x1, y1, ts.width + 2, ts.height + baseline + 2);
}

}
