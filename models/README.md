# 模型目录

将 YOLO ONNX 权重与类别名放在本目录。服务启动时扫描 `*.onnx`，并配对同名（或去尾数字）的 `*.names`。

## 约定

| 文件 | 说明 |
| --- | --- |
| `<id>.onnx` | 检测模型（ONNX Runtime） |
| `<id>.names` | UTF-8 文本，一类一行，顺序与 `class_id` 对应 |

示例：

```text
models/
├── models_vehicle.onnx
├── models_vehicle.names      # 例如一行：车
├── banmaxian.onnx
└── banmaxian.names           # 例如一行：斑马线
```

## GitHub 说明

`*.onnx` 默认被 `.gitignore` 忽略（体积较大）。克隆仓库后请自行拷贝权重到本目录，或改 `VP_MODELS_DIR` 指向你的模型路径。

`.names` 示例文件可以随仓库提交，便于对照类别顺序。
