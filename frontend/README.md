# VP Stream Service 前端控制台

## 项目描述

本目录是 **[VP Stream Service](https://github.com/Jeasendu/vp-stream-service)**（`vp-stream-service`）的 Web 控制台：在浏览器里管理「拉流 → YOLOv11 检测 → 质心跟踪 → OSD 画框 → 事件出口 → RTMP 推流」整条管线。

面向运维与联调场景，提供：

- **开流 / 停流**：填写拉流地址、推流基址、`task_id`、可选模型与设备 SN
- **多路状态**：查看每路健康度、FPS、延迟、实际 `push_url`
- **画面预览**：每路输出流的 MJPEG 预览窗口（画框图）
- **模型管理**：浏览 `models/` 目录；对运行中的流热切模型
- **跟踪开关**：按路开启 / 关闭质心跟踪
- **事件流**：通过 SSE（默认）或 WebSocket 实时查看检测事件与缩略图

技术形态为纯静态页（`index.html` + `app.js` + `styles.css`），**无构建步骤**；由 `vp_service` 挂载到 **`/console/`**，与 HTTP API 同源访问最稳妥。

仓库整体能力与编译说明见上级 [`README.md`](../README.md)。上游节点化框架致谢见文末。

---

## 访问（服务已在 WSL 跑着时）

在 **Windows 浏览器**打开（WSL2 一般会转发 localhost 端口）：

```text
http://127.0.0.1:8085/console/
```

页面会自动用当前主机作为 API 地址，并连接：

| 能力 | 接口 |
| --- | --- |
| 健康 / 流 / 模型 | `GET /health` `/streams` `/models` |
| 画面预览 | `GET /mjpeg?output_url=…`（控制台每路窗口）；`GET /preview?output_url=…` 单帧 JPEG |
| 开停流 / 切模型 / 跟踪 | `POST /` flag 0/1/2/7 |
| 事件 | 默认 **SSE** `GET /sse`；可选 WS `:9100` |

若从别的机器访问，把页眉「服务地址」改成 WSL 的 IP，例如 `http://172.x.x.x:8085`。

## 本地文件调试

也可直接打开 `index.html`，服务地址填 `http://127.0.0.1:8085` 后点「连接」。  
服务端已开 CORS；若仍 `Failed to fetch`，优先用同源页 `/console/`（浏览器对 `file://` 限制更严）。

## 环境变量

| 变量 | 说明 |
| --- | --- |
| `VP_FRONTEND_DIR` | 前端目录，默认 `./frontend`（相对 `vp_service` 启动目录） |

## 致谢

本控制台与后端管线基于开源项目 **[VideoPipe](https://github.com/sherlockchou86/video_pipe_c)**（[videopipe.cool](http://www.videopipe.cool)）的节点化视频分析框架构建与扩展。

感谢 **VideoPipe** 作者及社区提供的管线抽象、协议节点与示例，使本仓库得以在其之上实现多路服务、YOLOv11 推理、事件出口与 Web 控制台。

若你在本项目中受益，也请为上游仓库点亮 Star，并遵守其 [Apache License 2.0](https://github.com/sherlockchou86/video_pipe_c/blob/master/LICENSE) 许可。
