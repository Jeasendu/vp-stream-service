#[[
    VideoPipe relay: RTSP/RTMP/UDP/FFmpeg protocol nodes stay in the library.
    vp_relay: pull -> YOLO -> draw -> RTMP.
    vp_service: pull -> YOLO -> track -> [geo] -> draw -> event_sink -> RTMP
                + HTTP/WS/SSE (optional MQTT/geo via VP_WITH_MQTT).

    prepare in advance:
    1. OpenCV >= 4.6 (built with GStreamer support)
    2. GStreamer >= 1.14.5 (including gstreamer-rtsp-server, used by vp_rtsp_des_node)
    3. ONNX Runtime GPU C++ SDK + CUDA 12.8 + cuDNN 9 (for inference/)
    4. FFmpeg is optional
]]

cmake_minimum_required(VERSION 3.10)
project(video_pipe VERSION 1.0)

set(CMAKE_CXX_STANDARD 17)
# same default as the root project, but can be overridden with -DCMAKE_BUILD_TYPE=Release
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -fPIC -w -fdiagnostics-color=always -pthread")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/libs)

# optional for build, modify values when configure the project using 'cmake -DVP_WITH_FFMPEG=ON ..'
option(VP_WITH_FFMPEG "prepared FFMPEG or not? (enables nodes/ffio: vp_ff_src_node / vp_ff_des_node)" OFF)
option(VP_WITH_MQTT "MQTT telemetry + geo node (mosquitto/jsoncpp)" ON)

# OpenCV required
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV library status:")
message(STATUS "    version: ${OpenCV_VERSION}")
message(STATUS "    libraries: ${OpenCV_LIBS}")
message(STATUS "    include path: ${OpenCV_INCLUDE_DIRS}")
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 中文 OSD：有 opencv_freetype 时启用
include(CheckIncludeFileCXX)
set(CMAKE_REQUIRED_INCLUDES ${OpenCV_INCLUDE_DIRS})
check_include_file_cxx("opencv2/freetype.hpp" VP_HAVE_OPENCV_FREETYPE)
if(VP_HAVE_OPENCV_FREETYPE)
    add_compile_definitions(VP_HAVE_OPENCV_FREETYPE)
    message(STATUS "OpenCV freetype: ON (CJK OSD)")
else()
    message(STATUS "OpenCV freetype: OFF (CJK OSD falls back to ASCII)")
endif()

# Gstreamer required. 优先用 ~/opt/gstreamer-1.26，里面的 nvh264enc 才有 preset=p4。
if(EXISTS "$ENV{HOME}/opt/gstreamer-1.26/lib/x86_64-linux-gnu/pkgconfig")
    set(ENV{PKG_CONFIG_PATH} "$ENV{HOME}/opt/gstreamer-1.26/lib/x86_64-linux-gnu/pkgconfig:$ENV{PKG_CONFIG_PATH}")
endif()
include(FindPkgConfig)
unset(GST_FOUND CACHE)
unset(GSTAPP_FOUND CACHE)
unset(GST_RTSP_FOUND CACHE)
pkg_check_modules(GST   REQUIRED gstreamer-1.0)
pkg_check_modules(GSTAPP REQUIRED gstreamer-app-1.0)
pkg_check_modules(GST_RTSP REQUIRED gstreamer-rtsp-server-1.0)
message(STATUS "GStreamer library status:")
message(STATUS "    version: ${GST_VERSION}")
message(STATUS "    libraries: ${GST_LIBRARIES} ${GSTAPP_LIBRARIES} ${GST_RTSP_LIBRARIES}")
message(STATUS "    include path: ${GST_INCLUDE_DIRS}")
include_directories(${GST_INCLUDE_DIRS} ${GSTAPP_INCLUDE_DIRS} ${GST_RTSP_INCLUDE_DIRS})
set(GST_DEPEND_LIBS ${GST_LIBRARIES} ${GSTAPP_LIBRARIES} ${GST_RTSP_LIBRARIES})

set(VP_GST126 "$ENV{HOME}/opt/gstreamer-1.26")
set(VP_GPU_PIPE OFF)
if(EXISTS "${VP_GST126}/include/gstreamer-1.0/gst/cuda/gstcuda.h")
    set(VP_GPU_PIPE ON)
    include_directories(BEFORE "${VP_GST126}/include/gstreamer-1.0")
    add_compile_definitions(GST_USE_UNSTABLE_API VP_GPU_PIPE)
    list(APPEND GST_DEPEND_LIBS
        "${VP_GST126}/lib/x86_64-linux-gnu/libgstcuda-1.0.so"
        "${VP_GST126}/lib/x86_64-linux-gnu/libgstvideo-1.0.so"
        "/usr/lib/wsl/lib/libcuda.so.1")
    if(NOT CMAKE_CUDA_COMPILER)
        set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_ARCHITECTURES 89)
    find_package(CUDAToolkit REQUIRED)
    message(STATUS "GPU pipeline: GStreamer CUDA memory + NVDEC/NVENC")
endif()

# collect dependent libs for videopipe
list(APPEND VP_DEPEND_LIBS ${OpenCV_LIBS} ${GST_DEPEND_LIBS} stdc++fs)

# optional for FFmpeg
if(VP_WITH_FFMPEG)
    add_definitions(-DVP_WITH_FFMPEG)
    list(APPEND VP_DEPEND_LIBS avcodec avformat avdevice swscale swresample avutil)
endif()

# ONNX Runtime GPU C++ SDK for YOLOv11 inference node.
# 默认 /opt/onnxruntime-gpu (由 env/setup_video_pipe_env.sh 解压官方 GPU tgz 后软链)，
# 可用 cmake -DVP_ORT_ROOT=/your/ort/path .. 覆盖。
# 不再链接 cudart / nvinfer：CUDA EP 由 libonnxruntime.so 内部加载，
# 运行时需要 CUDA 12.8 与 cuDNN 9 的动态库在系统库搜索路径中。
set(VP_ORT_ROOT "/opt/onnxruntime-gpu" CACHE PATH "ONNX Runtime GPU C++ SDK root")
find_path(VP_ORT_INCLUDE onnxruntime_cxx_api.h
          HINTS ${VP_ORT_ROOT}/include /usr/local/include/onnxruntime /usr/include/onnxruntime REQUIRED)
find_library(VP_ORT_LIBRARY onnxruntime
             HINTS ${VP_ORT_ROOT}/lib /usr/local/lib REQUIRED)
include_directories(${VP_ORT_INCLUDE})
list(APPEND VP_DEPEND_LIBS ${VP_ORT_LIBRARY})
message(STATUS "ONNX Runtime: ${VP_ORT_LIBRARY}")
message(STATUS "ONNX Runtime headers: ${VP_ORT_INCLUDE}")

# collect source files for videopipe
file(GLOB_RECURSE NODES "${CMAKE_CURRENT_SOURCE_DIR}/nodes/*.cpp")
file(GLOB_RECURSE OBJECTS "${CMAKE_CURRENT_SOURCE_DIR}/objects/*.cpp")
file(GLOB_RECURSE UTILS "${CMAKE_CURRENT_SOURCE_DIR}/utils/*.cpp")
file(GLOB_RECURSE INFERENCE "${CMAKE_CURRENT_SOURCE_DIR}/inference/*.cpp")
file(GLOB_RECURSE DRAW "${CMAKE_CURRENT_SOURCE_DIR}/draw/*.cpp")
file(GLOB_RECURSE BUSINESS "${CMAKE_CURRENT_SOURCE_DIR}/business/*.cpp")
file(GLOB_RECURSE SERVICES "${CMAKE_CURRENT_SOURCE_DIR}/services/*.cpp")

# MQTT / 地理坐标：依赖 mosquitto + jsoncpp。找不到库时自动关掉，不挡主链路编译。
set(VP_MQTT_READY OFF)
if(VP_WITH_MQTT)
    find_path(VP_JSONCPP_INCLUDE json/json.h
              HINTS /usr/include/jsoncpp /usr/include)
    find_library(VP_JSONCPP_LIBRARY jsoncpp)
    find_library(VP_MOSQUITTO_LIBRARY mosquitto)
    find_library(VP_MOSQUITTOPP_LIBRARY mosquittopp)
    if(VP_JSONCPP_INCLUDE AND VP_JSONCPP_LIBRARY AND VP_MOSQUITTO_LIBRARY AND VP_MOSQUITTOPP_LIBRARY)
        set(VP_MQTT_READY ON)
        include_directories(${VP_JSONCPP_INCLUDE})
        list(APPEND VP_DEPEND_LIBS ${VP_JSONCPP_LIBRARY} ${VP_MOSQUITTOPP_LIBRARY} ${VP_MOSQUITTO_LIBRARY})
        list(APPEND VP_CPPS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/telemetry/mqtt_module.cpp")
        add_compile_definitions(VP_WITH_MQTT)
        message(STATUS "MQTT/geo: ON (${VP_MOSQUITTOPP_LIBRARY})")
    else()
        message(WARNING "MQTT/geo requested but mosquitto/jsoncpp not found; building without it. "
                        "Install: sudo apt-get install libmosquittopp-dev libmosquitto-dev libjsoncpp-dev")
        set(VP_WITH_MQTT OFF CACHE BOOL "MQTT telemetry + geo node (mosquitto/jsoncpp)" FORCE)
    endif()
endif()
if(NOT VP_MQTT_READY)
    list(FILTER BUSINESS EXCLUDE REGEX "vp_geo_node\\.cpp$")
endif()

list(APPEND VP_CPPS_SOURCES ${NODES} ${OBJECTS} ${UTILS} ${INFERENCE} ${DRAW} ${BUSINESS} ${SERVICES})
# GLOB 不会自动感知新建文件；显式补上，避免未重跑 cmake 时链接 undefined reference
list(APPEND VP_CPPS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/utils/vp_gst_codec.cpp")
list(REMOVE_DUPLICATES VP_CPPS_SOURCES)
if(VP_GPU_PIPE)
    list(APPEND VP_CPPS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/gpu/vp_cuda_kernels.cu")
endif()

# build for videopipe
add_library(${PROJECT_NAME} SHARED ${VP_CPPS_SOURCES})
target_link_libraries(${PROJECT_NAME} ${VP_DEPEND_LIBS})
if(VP_GPU_PIPE)
    target_link_libraries(${PROJECT_NAME} CUDA::cudart)
endif()
get_filename_component(VP_ORT_DIR "${VP_ORT_LIBRARY}" DIRECTORY)
set(VP_RUN_RPATH "${VP_ORT_DIR};/usr/local/cuda/lib64")
if(VP_GPU_PIPE)
    set(VP_RUN_RPATH "${VP_RUN_RPATH};${VP_GST126}/lib/x86_64-linux-gnu;/usr/lib/wsl/lib")
endif()
set_target_properties(${PROJECT_NAME} PROPERTIES BUILD_RPATH "${VP_RUN_RPATH}")

function(vp_apply_gst_rpath target_name)
    if(VP_GPU_PIPE)
        target_link_directories(${target_name} BEFORE PRIVATE "${VP_GST126}/lib/x86_64-linux-gnu")
        target_link_options(${target_name} PRIVATE "-Wl,--disable-new-dtags")
        target_link_libraries(${target_name} "-Wl,--no-as-needed" ${VP_GST_PRELOAD_PATHS} "-Wl,--as-needed")
        target_compile_definitions(${target_name} PRIVATE
            "VP_GST_PREFIX=\"${VP_GST126}\""
            "VP_GST_LIBDIR=\"${VP_GST126_LIB}\"")
    endif()
endfunction()

if(VP_GPU_PIPE)
    # 1.26 的 libgstvideo 依赖 1.26 的 libgstreamer；不把这个目录放在最前，链接器会拿到系统 1.20。
    target_link_directories(${PROJECT_NAME} BEFORE PUBLIC "${VP_GST126}/lib/x86_64-linux-gnu")
    # RUNPATH 只作用于直接依赖。插件是 dlopen 的，会落到系统 1.20 的 libgstcodecs 上，
    # 于是出现 undefined symbol: gst_codec_picture_set_user_data。改成 RPATH，并先加载 1.26 这些库。
    set(VP_GST126_LIB "${VP_GST126}/lib/x86_64-linux-gnu")
    set(VP_GST_PRELOAD_LIBS
        libgstreamer-1.0.so libgstbase-1.0.so libgstvideo-1.0.so libgstpbutils-1.0.so
        libgstallocators-1.0.so libgstapp-1.0.so libgstaudio-1.0.so libgsttag-1.0.so
        libgstcodecs-1.0.so libgstcodecparsers-1.0.so libgstcuda-1.0.so
        libgstrtp-1.0.so libgstrtsp-1.0.so libgstsdp-1.0.so libgstnet-1.0.so libgstriff-1.0.so)
    set(VP_GST_PRELOAD_PATHS "")
    foreach(name ${VP_GST_PRELOAD_LIBS})
        if(EXISTS "${VP_GST126_LIB}/${name}")
            list(APPEND VP_GST_PRELOAD_PATHS "${VP_GST126_LIB}/${name}")
        endif()
    endforeach()
    target_link_options(${PROJECT_NAME} PRIVATE "-Wl,--disable-new-dtags")
endif()

# relay app: pull -> infer -> draw -> push
add_executable(vp_relay "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
target_link_libraries(vp_relay ${PROJECT_NAME} ${VP_DEPEND_LIBS})
set_target_properties(vp_relay PROPERTIES BUILD_RPATH "${VP_RUN_RPATH}")
vp_apply_gst_rpath(vp_relay)

# service app: HTTP flags + business nodes around the same core pipeline
add_executable(vp_service "${CMAKE_CURRENT_SOURCE_DIR}/main_service.cpp")
target_link_libraries(vp_service ${PROJECT_NAME} ${VP_DEPEND_LIBS})
set_target_properties(vp_service PROPERTIES BUILD_RPATH "${VP_RUN_RPATH}")
vp_apply_gst_rpath(vp_service)
