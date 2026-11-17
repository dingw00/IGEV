# IGEV-Stereo 部署与工具使用

本文介绍 IGEV-Stereo 的模型导出、ONNX/TensorRT 评估和部署探索结果。命令均从 `IGEV-Stereo/` 目录运行。

## 环境与文件

部署脚本需要 CUDA 版 PyTorch、ONNX、带 `CUDAExecutionProvider` 的 ONNX Runtime GPU，以及 TensorRT 的 `trtexec`。脚本本身不需要 TensorRT Python bindings；若后续用 Python API 加载或检查 engine，则需安装匹配版本的 bindings。当前转换脚本构建 engine 时使用 `--skipInference`，构建成功后退出。

默认权重为 `pretrained_models/sceneflow.pth`，默认左右目测试图像来自 `demo-imgs/*/im0.png` 和 `demo-imgs/*/im1.png`。默认输入尺寸是 `1280×1024`，导出固定尺寸模型；左右图像会缩放到该尺寸。

模型和分析产物默认放在 `converted_models/`。脚本会创建需要的输出目录。命令行完整选项可用 `python <script>.py --help` 查看。

## 模型转换

### 导出并验证 ONNX

```bash
cd IGEV-Stereo
python convert_model.py --target onnx --precision fp32
```

脚本从 checkpoint 加载 FP32 PyTorch 模型，导出 `converted_models/igev_stereo_fp32.onnx`，然后用默认图片比较 ONNX CUDA 输出与 PyTorch FP32 输出。ONNX Runtime 会关闭 CPU fallback，并设置 CUDA provider 的 `use_tf32=0`。

### TensorRT 构建

对已有 ONNX 直接构建：

```bash
python convert_model.py --target trt \
  --from_onnx converted_models/igev_stereo_fp32.onnx \
  --engine_output converted_models/igev_stereo_fp32.engine
```

已有 ONNX 会直接传给 `trtexec`；该路径不加载 PyTorch 权重或图片。TensorRT 命令包含 `--noTF32 --skipInference`，构建结束后直接退出。可通过 `--builderOptimizationLevel 0` 到 `5` 设置 builder 优化等级；不传时使用 TensorRT 默认值。

如果指定的 `--from_onnx` 文件不存在，脚本会先导出 ONNX，再构建 engine，因此需要 checkpoint、CUDA 和可用的左右目图片。

### 一次完成导出和构建

```bash
python convert_model.py --target all --precision fp32
```

`all` 会导出 ONNX、运行 ONNX 与 PyTorch 的精度对比，再构建 TensorRT engine。构建时跳过 engine 推理，不会在此流程中测 engine 精度。

### FP16 与混合精度

FP16 ONNX（模型输入输出和 `GridSample` 仍保持 FP32，以兼容 ONNX Runtime CUDA）：

```bash
python convert_model.py --target onnx --precision fp16
```

混合精度需要显式指定模块。示例只将 `spx_gru` 和 `spx_2_gru` 中可转换的卷积及简单激活设为 FP16，模型输入输出仍为 FP32：

```bash
python convert_model.py --target onnx --precision mixed \
  --fp16_modules spx_gru spx_2_gru
```

`--fp16_modules` 仅能与 `--precision mixed` 一起使用；未指定模块时脚本会报错。导出的 ONNX 按精度命名，例如 `igev_stereo_mixed.onnx`。如需避免覆盖默认 engine 名称，构建不同精度模型时请显式传入 `--engine_output`。

模块 scope 使用 PyTorch 模块路径，例如 `spx_2_gru` 或 `spx_2_gru.conv1`。只有所选 scope 下的 `Conv`、`ConvTranspose`、`Relu`、`LeakyRelu`、`Clip` 参与 FP16 转换，其余算子保持 FP32；没有匹配到可转换节点的 scope 会报错。转换后会清理冗余 Cast/Identity 和不可达节点，避免未选中分支发生额外的 FP16 舍入。混合精度仍可能改变结果，需单独评估数值误差和速度。

对已存在的 ONNX 使用 `--target trt` 时，`--precision` 和 `--fp16_modules` 不会重新转换其精度；请先导出所需精度的 ONNX，再构建 engine。

### 大型零常量压缩与去重

`--onnx_compact_constants` 默认关闭，可与 FP32、FP16、混合精度导出组合使用。旧导出器会将 `GridSample` 的全零坐标张量重复嵌入 ONNX；历史默认尺寸、32 次迭代模型中，128 份 FP32 零常量约占 **360 MiB**。这不是模型参数变多，而是常量存储膨胀。

开启后，脚本用 `ConstantOfShape` 替换至少 **1 MiB** 的 FP32 全正零 `Constant`，仅存储 INT64 形状和单个 FP32 零，并对相同的常量节点去重。负零不会被替换成正零；模型权重、计算精度、输入尺寸和迭代次数保持不变。此优化不压缩任意 initializer 权重，也不是 FP16 量化。

```bash
# 导出 FP32，并保存相邻的 igev_stereo_fp32_optimized.onnx 副本。
python convert_model.py --target onnx --precision fp32 \
  --onnx_compact_constants

# 混合精度转换后再压缩常量，验证使用优化后的 ONNX。
python convert_model.py --target onnx --precision mixed \
  --fp16_modules spx_gru spx_2_gru --onnx_compact_constants

# 压缩已有 ONNX，再构建 engine；无需重新加载 checkpoint 或图片。
python convert_model.py --target trt \
  --from_onnx converted_models/igev_stereo_fp32.onnx \
  --engine_output converted_models/igev_stereo_fp32_optimized.engine \
  --onnx_compact_constants
```

新导出时先完成精度转换，再执行常量优化。默认保存到相邻的 `*_optimized.onnx`，原 ONNX 保留；若输入文件名已经以 `_optimized.onnx` 结尾，则在检查通过后原地保存，不重复追加后缀。后续 ONNX 验证和 TRT 构建均使用优化后的文件，脚本会报告优化前后的节点数量及 ONNX 文件大小。

**ONNX 文件变小不保证 TensorRT engine 变小、显存下降或推理加速。** TensorRT 构建时可能把 `ConstantOfShape` 再次展开为常量缓冲区。该开关主要解决 ONNX 存储膨胀，部署收益仍需在目标设备上实测。


### 常用参数

| 参数 | 用途 |
| --- | --- |
| `--restore_ckpt` | 指定 PyTorch checkpoint |
| `--target onnx/trt/all` | 选择 ONNX 导出、仅 TRT 构建或完整流程 |
| `--precision fp32/fp16/mixed` | 选择 ONNX 导出精度 |
| `--fp16_modules ...` | 混合精度时指定 FP16 模块 scope |
| `--onnx_compact_constants` | 可选压缩大型 FP32 正零常量并去重，默认关闭，输出 `*_optimized.onnx` |
| `--from_onnx` | 指定 TRT 输入 ONNX；默认位于 `converted_models/` |
| `--engine_output` | 指定 TensorRT engine 输出路径 |
| `--builderOptimizationLevel 0..5` | 设置 TensorRT builder 优化等级 |
| `--left_imgs` / `--right_imgs` | 指定左右目图片 glob |
| `--input_width` / `--input_height` | 固定输入尺寸，必须为 32 的倍数 |
| `--batch_size` | 固定导出 batch 大小，默认 1 |
| `--max_samples` | 限制精度对比图片对数量，0 表示全部 |
| `--valid_iters` | 模型推理迭代数，默认 32 |

例如：

```bash
python convert_model.py --target onnx --precision fp32 \
  --restore_ckpt pretrained_models/sceneflow.pth \
  --left_imgs '/data/stereo/*/im0.png' \
  --right_imgs '/data/stereo/*/im1.png' \
  --input_width 1280 --input_height 1024 --max_samples 2
```

## 模型评估

`evaluate_model.py` 的 `--model` 是必填参数，不会自动选择模型。传文件名时，脚本优先在 `converted_models/` 下查找；若不存在，再按给定的相对路径或绝对路径查找。可以一次评估多个 ONNX 或 engine：

```bash
python evaluate_model.py --accuracy --speed \
  --model igev_stereo_fp32.onnx igev_stereo_fp16.onnx igev_stereo_fp32.engine
```

单独测准确性或速度：

```bash
python evaluate_model.py --accuracy --model igev_stereo_fp32.onnx
python evaluate_model.py --speed --model igev_stereo_fp32.engine
```

`--accuracy` 将后端输出与 checkpoint 加载出的 PyTorch FP32 输出比较，报告每对图片和 Overall 的 Max abs、Mean abs、RMSE，**不是与 ground truth 视差真值比较**。`--speed` 默认预热 2 次、计时 5 次，可用 `--warmup` 和 `--iterations` 修改。评估也可通过 `--left_imgs`、`--right_imgs`、`--input_width`、`--input_height` 和 `--valid_iters` 指定输入配置。

显式路径示例：

```bash
python evaluate_model.py --accuracy --model /data/models/custom.engine
python evaluate_model.py --speed --model ./converted_models/igev_stereo_fp32.onnx
```
