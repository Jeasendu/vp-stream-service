# VideoPipe（video_pipe）

节点化视频分析服务：**拉流 → YOLOv11 检测 → 质心跟踪 → 中文 OSD → 事件出口 → RTMP 推流**。

配套静态控制台在 [`frontend/`](frontend/README.md)：服务启动后浏览器打开 **`http://127.0.0.1:8085/console/`**（与 WSL 中的 `vp_service` 同源）。可开停流、切模型、看 `/streams` 健康状态，并用 SSE/WebSocket 收事件。

| 能力 | 说明 |
| --- | --- |
| 多路并发 | 每个 `output_url` 一路独立管线；可同模或异模 |
| 多模型 | `models/` 目录扫描；同流可热切换（flag2） |
| 中文 OSD | `.names` 里的 UTF-8 类别名画到推流画面 |
| 事件出口 | 存图 + JSON，经 WebSocket / SSE / HTTP 轮询 |
| 可选扩展 | MQTT + 地理投影（编译开关 `VP_WITH_MQTT`） |

业务范围：**检测 + 跟踪**（ROI / 过线 / 聚集 / 测速 / 逆行等未纳入本子集）。

---

## 目录

1. [两个程序](#两个程序)
2. [管线结构](#管线结构)
3. [快速开始](#快速开始)
4. [多路与推流地址](#多路与推流地址)
5. [HTTP 接口](#http-接口)
6. [事件出口](#事件出口)
7. [模型约定](#模型约定)
8. [环境变量](#环境变量)
9. [依赖与编译](#依赖与编译)
10. [源码结构](#源码结构)
11. [致谢与许可](#致谢与许可)

---

## 两个程序

| 程序 | 用途 | 启动 |
| --- | --- | --- |
| `vp_relay` | 单路演示，无 HTTP | `./vp_relay <拉流URL> <推流URL> [onnx]` |
| `vp_service` | 多路服务（本文重点） | `./vp_service [端口=8085] [默认onnx]` |

共享库：`build/libs/libvideo_pipe.so`。

`vp_service` 启动后默认监听：

| 端口 | 用途 |
| --- | --- |
| `8085` | HTTP 控制、SSE、事件图片 |
| `9100` | WebSocket 事件（可用 `VP_WS_PORT` 改） |

`Ctrl+C` / `SIGTERM` 会先停光所有流，再退出 HTTP / WS。

---

## 管线结构

### vp_relay

```text
src(rtsp|rtmp) → yolo11_ort → box_draw → rtmp_des
```

### vp_service（每路）

```text
src(rtsp|rtmp)
  → yolo11_ort          # 可热切换权重
  → centroid_track      # 默认开；flag7 可关
  → geo                 # 可选，需 VP_WITH_MQTT
  → box_draw            # 中文类别 OSD
  → event_sink          # 存图 + JSON 广播
  → rtmp_des            # 推流 URL = output_url + "_" + channel
```

检测到 `$HOME/opt/gstreamer-1.26` 且含 CUDA 插件时，自动走 **GPU 全路径**（解码 / letterbox / 推理 / NMS / 画框 / 编码尽量留在 GPU）。

库内还保留 UDP/RTP、可选 FFmpeg（`-DVP_WITH_FFMPEG=ON`）等协议节点；默认入口用 RTSP/RTMP。

---

## 快速开始

```bash
# 编译
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 准备模型：./models/<id>.onnx + 同名 .names（每行一个中文类别）
# 在 video_pipe 目录启动（这样才能找到 ./frontend、./models）
./build/vp_service 8085
```

浏览器打开控制台：[`http://127.0.0.1:8085/console/`](http://127.0.0.1:8085/console/)

开一路流（也可用控制台表单）：

```bash
curl -s -X POST http://127.0.0.1:8085/ \
  -H 'Content-Type: application/json' \
  -d '{
    "flag": 0,
    "video_file": "rtmp://live.example.com/live/in1",
    "output_url": "rtmp://live.example.com/live/out1",
    "task_id": "demo1",
    "model_id": "aqm"
  }'
```

典型响应（**异步开流**，立刻返回，后台建图）：

```json
{
  "status": "Starting",
  "task_id": "demo1",
  "output_url": "rtmp://live.example.com/live/out1",
  "push_url": "rtmp://live.example.com/live/out1_0",
  "channel": 0,
  "model": "aqm",
  "model_path": "./models/aqm.onnx",
  "classes": 2,
  "health": "starting",
  "running": false
}
```

播放 / 订阅请用 **`push_url`**，不要用请求里的 `output_url`。

查状态：

```bash
curl -s http://127.0.0.1:8085/streams
curl -s http://127.0.0.1:8085/health
curl -s http://127.0.0.1:8085/models
```

---

## 多路与推流地址

### 主键与 channel

| 概念 | 含义 |
| --- | --- |
| `output_url` | 业务主键；相同则不会新建第二路 |
| `channel` | 服务为每个 `output_url` **粘性分配**的整数 |
| `push_url` | 实际推流地址 = `output_url + "_" + channel` |

例子：

- 请求 `output_url=rtmp://host/live/out1` → 首次分配 `channel=0` → **`push_url=…/out1_0`**
- 停流后再开同一 `output_url` → **仍是 channel 0 / 同一 push_url**
- 另一路 `…/out2` → `channel=1` → `…/out2_1`

### 生命周期

| 动作 | 行为 |
| --- | --- |
| flag0 新流 | 登记后后台异步建图；HTTP 立即返回 `Starting` + `push_url` |
| flag0 同 `output_url` 已在跑 | 返回 `AlreadyRunning`（忽略新参数） |
| flag0 上次失败（`health=error`） | 允许同 key **重建** |
| flag1 | 停流并从注册表移除（channel 映射保留） |
| 进程退出 | `stop_all` 停光所有流 |

### health 含义（`GET /streams`）

| health | 含义 |
| --- | --- |
| `starting` | 后台正在加载模型 / 建图 |
| `waiting` | 已启动，尚未收到帧 |
| `ok` | 近期有帧推出（约 5s 内） |
| `stalled` | 已启动但长时间无帧 |
| `error` | 开流失败，见字段 `error` |
| `stopped` | 已停止 |

`/streams` 同时给出 `fps`、`latency_ms`、`last_frame_age_ms`、`model_id`、`track_enabled` 等。

---

## HTTP 接口

- 控制：`POST /`，`Content-Type: application/json`
- 必填：`flag`（数字或字符串）
- 多路键：`output_url`
- 失败多数为 HTTP 400：`{"status":"error","message":"..."}`

### 辅助 GET

| 路径 | 说明 |
| --- | --- |
| `GET /health` | 进程存活；含 `ws_port` |
| `GET /streams` | 当前流列表与健康信息 |
| `GET /models` | 已扫描模型 id / 路径 / 中文类别 |
| `GET /event/latest?output_url=...` | 该路最近一次事件 JSON |
| `GET /sse`、`GET /events` | SSE 推送（`data: {json}\n\n` + 心跳） |
| `GET /files/{task_id}/...` | 事件图片静态访问 |

### flag 一览

| flag | 作用 | 主要字段 |
| --- | --- | --- |
| `0` | 开流 | `video_file`、`output_url`、`task_id`；模型见下；可选 `device_sn` |
| `1` | 停流 | `output_url` |
| `2` | 同流热切模型 | `output_url` + 模型字段 |
| `7` | 跟踪开关 | `output_url` + `track_enabled` 或 `enabled` |
| `11` | MQTT（可选） | `mqtt_operation=get_status\|configure` |
| `12` | 地理实时（可选） | `enabled`、`base_hfov`、`device_sn`… |

**模型字段（flag0 / flag2）任选其一：**

| 字段 | 含义 |
| --- | --- |
| `model_id` 或 `type` | `models/` 目录内的 id（如 `aqm`） |
| `model` 或 `model_path` | ONNX 路径 |
| 都不写 | 用启动参数里的默认 onnx |

### 示例

开流（已见上文）。同流切模型：

```bash
curl -s -X POST http://127.0.0.1:8085/ \
  -H 'Content-Type: application/json' \
  -d '{
    "flag": 2,
    "output_url": "rtmp://live.example.com/live/out1",
    "model_id": "bus"
  }'
```

第二路异模：

```bash
curl -s -X POST http://127.0.0.1:8085/ \
  -H 'Content-Type: application/json' \
  -d '{
    "flag": 0,
    "video_file": "rtmp://live.example.com/live/in2",
    "output_url": "rtmp://live.example.com/live/out2",
    "task_id": "demo2",
    "model_id": "car_type_detect_yolov11"
  }'
```

关跟踪 / 停流：

```bash
curl -s -X POST http://127.0.0.1:8085/ \
  -H 'Content-Type: application/json' \
  -d '{
    "flag": 7,
    "output_url": "rtmp://live.example.com/live/out1",
    "track_enabled": false
  }'

curl -s -X POST http://127.0.0.1:8085/ \
  -H 'Content-Type: application/json' \
  -d '{"flag": 1, "output_url": "rtmp://live.example.com/live/out1"}'
```

---

## 事件出口

有检测时按节拍落盘并广播（默认约 **10s** 存图 / 推送一次）。

| 通道 | 地址 | 说明 |
| --- | --- | --- |
| WebSocket | `ws://<host>:9100/` | 文本帧 JSON；Linux 构建可用 |
| SSE | `GET /sse`、`GET /events` | 全平台；带心跳 |
| HTTP 轮询 | `GET /event/latest?output_url=...` | 与推送同结构 |
| 图片 | `./{task_id}/{ms}.jpg`、`*_origin.jpg` | 经 `/files/...` 访问 |

常见 JSON 字段：

| 字段 | 说明 |
| --- | --- |
| `task_id` / `output_url` / `drone_id` / `date_time` | 任务与时间 |
| `detections` | 框、类别、置信度；跟踪开时有 `track_id`；geo 有效时有经纬度 |
| `counts` | 当前帧类别计数 |
| `URL` / `origin_Url` / `Filesize` / `filePixels` | 标注图与原图 |
| `base64_image` | 16×9 缩略图 Data URL |

图片 URL 前缀由 `VP_EVENT_URL_PREFIX` 控制（默认 `http://127.0.0.1:8085/files`）。

---

## 模型约定

目录默认 `./models`（`VP_MODELS_DIR` 可改）。每个模型一对文件：

```text
models/
  aqm.onnx
  aqm.names          # 每行一个 UTF-8 中文类别，顺序 = class_id
  bus.onnx
  bus.names
```

`GET /models` 可查看扫描结果。仓库默认**不提交** `*.onnx`（见 [`models/README.md`](models/README.md)），克隆后请自行放入权重。

推理侧约定：

| 项 | 要求 |
| --- | --- |
| 格式 | YOLO 系 ONNX，**不含 NMS**（NMS 在节点 / CUDA 侧） |
| 精度 | FP32 |
| 布局 | 固定 NCHW letterbox |
| 输出 | `[1, C, N]` 或 `[1, N, C]` |

---

## 环境变量

| 变量 | 作用 |
| --- | --- |
| `VP_DECODER` | 覆盖拉流解码器（默认与 `vp_relay` 相同自动探测，优先 `nvh264dec`） |
| `VP_ENCODER` | 覆盖推流编码器（默认自动探测，优先 `nvh264enc`） |
| `VP_BITRATE` | 覆盖推流码率数值（单位随编码器） |
| `VP_WS_PORT` | WebSocket 端口，默认 `9100` |
| `VP_EVENT_URL_PREFIX` | 事件图片 URL 前缀 |
| `VP_MODELS_DIR` | 模型目录，默认 `./models` |
| `VP_CJK_FONT` | 中文 OSD 字体路径（Noto / 文泉驿等） |
| `VP_MQTT_HOST` / `VP_MQTT_PORT` | MQTT 地址 |
| `VP_MQTT_USER` / `VP_MQTT_PASS` | MQTT 鉴权 |
| `VP_MQTT_SN` | 默认设备 SN |

---

## 依赖与编译

推荐：**Ubuntu 22.04 / WSL2**，NVIDIA GPU + NVDEC/NVENC。  
`CMAKE_CUDA_ARCHITECTURES` 默认 `89`（RTX 40 系）；换卡请在 CMake 中覆盖。

| 组件 | 要求 |
| --- | --- |
| 编译器 | GCC，C++17；CMake ≥ 3.18；pkg-config |
| OpenCV | ≥ 4.6，需带 GStreamer；有 `opencv_freetype` 时中文 OSD 更完整 |
| GStreamer | `gstreamer-1.0`、`app`、`rtsp-server`；GPU 优先 `$HOME/opt/gstreamer-1.26` |
| CUDA / cuDNN | Toolkit 12.8，cuDNN 9 |
| ONNX Runtime | GPU C++ SDK，默认 `/opt/onnxruntime-gpu`（`-DVP_ORT_ROOT=`） |
| FFmpeg | 可选（`-DVP_WITH_FFMPEG=ON`） |
| MQTT / geo | 可选：`libmosquittopp-dev` `libmosquitto-dev` `libjsoncpp-dev` |

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

| CMake 选项 | 默认 | 说明 |
| --- | --- | --- |
| `VP_WITH_MQTT` | `ON` | 缺依赖时自动关闭并告警 |
| `VP_WITH_FFMPEG` | `OFF` | 启用 `nodes/ffio` |
| `VP_ORT_ROOT` | `/opt/onnxruntime-gpu` | ORT 安装根目录 |

产物：`build/vp_relay`、`build/vp_service`、`build/libs/libvideo_pipe.so`。

单路 relay 示例：

```bash
./build/vp_relay \
  rtsp://user:pass@192.168.1.10:554/stream \
  rtmp://192.168.1.20/live/out \
  ./models/models_vehicle.onnx
```

---

## 源码结构

```text
video_pipe/
├── frontend/        # Web 控制台（/console/）
├── nodes/           # 协议与基础节点（src/des、rtsp/rtmp/udp…）
├── inference/       # YOLOv11 ONNX Runtime（支持 reload）
├── draw/            # 画框 + 中文文字
├── business/        # 跟踪 / event_sink / 可选 geo
├── services/        # StreamPipeline、HTTP、EventHub、ModelCatalog
├── telemetry/       # MQTT（可选）
├── gpu/             # CUDA letterbox / NMS / NV12 画框（可选）
├── objects/         # frame_meta、detection
├── models/          # *.names 示例；*.onnx 需自行放置（见 models/README.md）
├── main.cpp         # vp_relay
└── main_service.cpp # vp_service
```

| 模块 | 路径 |
| --- | --- |
| YOLO（可热切换） | `inference/vp_yolo11_ort_node` |
| 质心跟踪 | `business/vp_centroid_track_node` |
| 中文 OSD | `draw/vp_box_draw_node`、`draw/vp_cjk_text` |
| 模型目录 | `services/model_catalog` |
| 多路注册表 | `services/stream_pipeline` |
| HTTP | `services/http_api` |
| WS / SSE | `services/event_hub` |
| 事件存图 | `business/vp_event_sink_node` |
| MQTT | `telemetry/mqtt_module` |
| 地理投影 | `business/vp_geo_node` |


## 致谢与许可

本仓库在开源项目 **[VideoPipe](https://github.com/sherlockchou86/video_pipe_c)**（[官网](http://www.videopipe.cool) / [中文说明](https://github.com/sherlockchou86/video_pipe_c/blob/master/README_CN.md)）之上构建：保留其节点化管线与协议节点思路，并扩展为多路 `vp_service`、YOLOv11（ONNX Runtime）、事件出口与 [`frontend/`](frontend/README.md) Web 控制台。

感谢 **VideoPipe** 作者及社区的贡献。若本项目对你有帮助，也请支持上游：[Star video_pipe_c](https://github.com/sherlockchou86/video_pipe_c)。

许可与上游一致：**Apache License 2.0**，见 [`LICENSE`](LICENSE)。

### 上传 GitHub 前请确认

- 已配置 [`.gitignore`](.gitignore)：不含 `build/`、`log/`、`*.onnx`、运行期 `*.jpg` 等
- 大模型权重请按 [`models/README.md`](models/README.md) 自行分发，勿强行提交超大 ONNX
- 勿提交含真实推流地址密钥、MQTT 密码的本地配置
