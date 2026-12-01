#include "vp_gst_codec.h"

#include <gst/gst.h>

namespace vp_utils {
namespace {

bool gst_has_element(const char* factory_name) {
    GstElementFactory* factory = gst_element_factory_find(factory_name);
    if (!factory) return false;
    gst_object_unref(factory);
    return true;
}

bool element_has_enum_nick(const char* factory_name, const char* prop, const char* nick) {
    GstElement* element = gst_element_factory_make(factory_name, nullptr);
    if (!element) return false;
    GParamSpec* spec = g_object_class_find_property(G_OBJECT_GET_CLASS(element), prop);
    bool found = false;
    if (spec && G_IS_PARAM_SPEC_ENUM(spec)) {
        GEnumClass* enum_class = G_ENUM_CLASS(g_type_class_ref(spec->value_type));
        found = g_enum_get_value_by_nick(enum_class, nick) != nullptr;
        g_type_class_unref(enum_class);
    }
    gst_object_unref(element);
    return found;
}

// nvv4l2h264enc 多为 bit/s；x264enc 为 kbit/s；nvh264enc 随版本读 blurb。
int bitrate_for_encoder(const char* encoder_factory, int kbps) {
    GstElement* element = gst_element_factory_make(encoder_factory, nullptr);
    if (!element) return kbps;
    GParamSpec* spec = g_object_class_find_property(G_OBJECT_GET_CLASS(element), "bitrate");
    int bitrate = kbps;
    if (spec) {
        const gchar* blurb = g_param_spec_get_blurb(spec);
        const bool kbit = blurb && (g_strrstr(blurb, "kbit") || g_strrstr(blurb, "kbps"));
        bitrate = kbit ? kbps : kbps * 1000;
    }
    gst_object_unref(element);
    return bitrate;
}

}  // namespace

GstCodecChoice pick_gst_codec(int target_kbps) {
    GstCodecChoice choice;
    // WSL 上常有 nvh264dec 但无可用 NVENC，编解码分开选。
    if (gst_has_element("nvv4l2decoder")) {
        choice.decoder = "nvv4l2decoder ! nvvideoconvert";
    } else if (gst_has_element("nvh264dec")) {
        choice.decoder = "nvh264dec";
    } else {
        choice.decoder = "avdec_h264";
    }

    // GStreamer 1.22+ nvh264enc 用 p1–p7；1.20 旧预设在 4090 上常被拒绝。
    if (element_has_enum_nick("nvh264enc", "preset", "p4")) {
        choice.encoder = "nvh264enc preset=p4";
        if (element_has_enum_nick("nvh264enc", "rc-mode", "cbr")) {
            choice.encoder += " rc-mode=cbr";
        } else if (element_has_enum_nick("nvh264enc", "rate-control", "cbr")) {
            choice.encoder += " rate-control=cbr";
        }
        choice.bitrate = bitrate_for_encoder("nvh264enc", target_kbps);
        choice.name = "nvdec+nvenc";
    } else if (gst_has_element("nvv4l2h264enc")) {
        choice.encoder = "nvvideoconvert ! nvv4l2h264enc";
        choice.bitrate = bitrate_for_encoder("nvv4l2h264enc", target_kbps);
        choice.name = "nvdec+nvenc";
    } else {
        choice.encoder = "x264enc tune=zerolatency speed-preset=ultrafast";
        choice.bitrate = bitrate_for_encoder("x264enc", target_kbps);
        choice.name = gst_has_element("nvh264dec") ? "nvdec+x264" : "cpu";
    }
    return choice;
}

}  // namespace vp_utils
