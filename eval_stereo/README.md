# 仿真 3D 茶叶双目匹配模型测评框架（`eval_stereo`）

针对仿真 3D 茶叶双目数据集 `data/tea_stereo_250_scenes_20261211_094613` 的统一测评框架，支持 **GGEV / IGEV / FFLO** 三类模型，兼容 **PyTorch (`.pth`) / ONNX (`.onnx`) / TensorRT (`.engine`)** 三种格式。

---

## 1. 怎么用（复制粘贴区）

一行命令即可完成评测：**默认跑 `old_50` 的 `test` 集**，自动按扩展名识别 `.pth`/`.onnx`/`.engine`，重复 `--model` 即可多模型横向对比（支持 `<family>:<path>` 或 `<name>:<family>:<path>`，`family ∈ {ggev, igev, fflo}`）。

```powershell
# 单模型默认评测（old_50 test 集）
python -m eval_stereo.run_eval --model ggev:GGEV/models/GGEV_it32_1280_1024.onnx

# 多模型跨格式对比 + 导出前 5 个困难样本可视化
python -m eval_stereo.run_eval `
  --model ggev_onnx:ggev:GGEV/models/GGEV_it32_1280_1024.onnx `
  --model igev_trt:igev:IGEV-Stereo/converted_models/igev_stereo_fp32.engine `
  --model fflo_onnx:fflo:IGEV-Stereo/converted_models/FFLONet.onnx `
  --batches old_50 --splits test --save-vis 5 --output-dir eval_results/compare
```

**常用可选参数**（完整默认值见 `python -m eval_stereo.run_eval --help`）：
- **数据筛选**：`--dataset-root`、`--dataset-type auto|tea|eth3d|middlebury|tartanair`（默认自动识别）、`--batches`、`--splits`、`--all-splits`、`--seeds`、`--angles`、`--max-samples`、`--skip-missing`
- **推理配置**：`--device`（默认 `cuda:0`）、`--ort-provider cuda|cpu`、`--allow-tf32`（默认关）、`--iters 32` / `--mixed-precision`（仅 PyTorch）、`--warmup 2`
- **预处理覆写**：`--color-mode RGB|BGR`、`--input-scale raw_255|zero_one|minus_one_one|imagenet`、`--resize-width` / `--resize-height`
- **源码与输出**：`--ggev-repo` / `--igev-repo` / `--fflo-repo`（PyTorch 用）、`--eval-depth`（算 mm 深度误差）、`--output-dir`、`--save-vis K`、`--save-pred`

**Python 数据读取接口**：
```python
from eval_stereo.dataset import TeaStereoDataset
ds = TeaStereoDataset(r"E:\HYKJ\IGEV\data\tea_stereo_250_scenes_20261211_094613", batches=["old_50"], splits=["test"])
s = ds[0]  # s.left_rgb, s.right_rgb, s.disp_gt, s.masks['valid'|'plant'|'ground'|'consistent_diag'], s.meta
```

**外部数据集**：支持 ETH3D、Middlebury Eval3 和 TartanAir 双目目录；通常可直接把数据集根目录传给 `--dataset-root` 自动识别。

---

## 2. 框架架构与目录结构

```text
eval_stereo/
├── README.md                 # 本设计及使用文档
├── __init__.py
├── dataset.py                # 茶叶、ETH3D、Middlebury、TartanAir 数据集接口
├── preprocessors.py          # 模型专属预处理/后处理（PreprocessSpec / StereoPreprocessor）
├── backends/
│   ├── __init__.py           # 后端工厂 create_backend()
│   ├── base.py               # StereoBackend 抽象基类
│   ├── pytorch_backend.py    # PyTorch (.pth / .pt) 推理后端（GGEV / IGEV / FFLO）
│   ├── onnx_backend.py       # ONNX Runtime (.onnx) 推理后端（默认关闭 TF32）
│   └── trt_backend.py        # TensorRT (.engine / .trt) 推理后端（基于 PyTorch CUDA 显存）
├── metrics.py                # 视差/深度误差指标与 5 类掩码分层聚合
├── runner.py                 # 测评主流程（预热、精度、耗时、显存、可视化、报告导出）
└── run_eval.py               # 命令行入口
test/
└── test_eval_stereo.py       # 单元测试（数据集读取、预处理/后处理、指标计算、工厂路由）
```

### 核心模块说明（`eval_stereo/`）

- `dataset.py`：`TeaStereoDataset` / `StereoSample`，按 `index.json` 筛选批次/划分/场景 seed/方位角，读取左右 RGB 图、`disp_px.npy`（回退 `.pfm`）、4 类布尔掩码及相机内外参元数据；
- `preprocessors.py`：`PreprocessSpec` / `StereoPreprocessor`，内置 GGEV / IGEV / FFLO 各自的输入契约（默认 RGB、`[0, 255]` `float32` NCHW、32 倍数 Padding），支持参数覆写以及缩放后的视差按 `orig_W / model_W` 比例还原；
- `backends/`：统一 `StereoBackend` 接口，自动按后缀路由至 `pytorch_backend.py`（`.pth`/`.pt`，支持 `core` 包隔离防 IGEV/FFLO 命名冲突）、`onnx_backend.py`（`.onnx`，默认关闭 TF32 且自动预加载 CUDA DLL）与 `trt_backend.py`（`.engine`/`.trt`，基于 PyTorch CUDA 缓冲）；
- `metrics.py`：计算 `EPE / RMSE / Median / P95 / P99 / Max / Bad-1/2/3/5px / D1-all` 与可选深度误差（mm），并按 `all_valid`、`plant`、`ground`、`consistent_diag`、`inconsistent_diag` 五类区域分层汇总；
- `runner.py` & `run_eval.py`：Warmup、耗时/FPS 统计、导出 `summary.json`、`*_per_view.csv`、`comparison.md` 与 Top-K 误差可视化拼图。

---

## 3. 各模型输入预处理契约

经核对三类模型源码与导出图：

| 模型 | 色彩空间 | 张量格式 | 外部数值范围 | 模型内部归一化（外部勿重复） | 尺寸对齐 |
|---|---|---|---|---|---|
| **GGEV** | RGB | `NCHW`, `float32` | `[0, 255]` | ImageNet mean/std | 32 的倍数（`1024×1280` 无需 Pad） |
| **IGEV** | RGB | `NCHW`, `float32` | `[0, 255]` | `2 * (x / 255.0) - 1.0` | 32 的倍数（`divis_by=32`） |
| **FFLO** | RGB | `NCHW`, `float32` | `[0, 255]` | `2 * (x / 255.0) - 1.0` | 32 的倍数（`divis_by=32`） |

框架的 `StereoPreprocessor` 会自动处理：
1. 色彩空间转换（默认 RGB，可覆写 BGR）；
2. 数值归一化（默认 `raw_255` 直接转 `float32`）；
3. 若模型为固定尺寸 ONNX/TRT 且输入分辨率与样本不同，自动缩放并在后处理阶段将输出视差乘以 `orig_W / model_W` 还原像素尺度；
4. 若输入宽高不是 32 的倍数，按 `InputPadder` 规则做边缘填充并在后处理裁剪还原。

---

## 4. 评测指标与分层掩码

### 4.1 评测指标
- **视差误差（px）**：`EPE (MAE)`、`RMSE`、`Median AE`、`P95`、`P99`、`Max Error`
- **坏点率（%）**：`Bad-1px`、`Bad-2px`、`Bad-3px`、`Bad-5px`、`D1-all`（`|e| > 3px` 且 `|e| / gt > 5%`）
- **深度误差（mm，可选 `--eval-depth`）**：利用各视角 `metadata.json` 中的 `fx` 与 `baseline_m` 计算 `Z = fx * baseline_m / disp`，统计 `Depth MAE (mm)` 与 `Depth RMSE (mm)`
- **运行性能**：单帧推理耗时 `mean / median / P95 (ms)`、`FPS`、GPU 峰值显存（MB）

### 4.2 分层掩码区域
每个视角与整体汇总均按以下 5 个区域独立统计（均与 `valid.png` 取交集，避免无效零填充像素污染）：
1. `all_valid`：`valid`（全部有效像素）
2. `plant`：`valid & left_plant`（茶叶冠层前景，**核心关注指标**）
3. `ground`：`valid & left_ground`（地面背景）
4. `consistent_diag`：`valid & visible_consistent_diagnostic`（左右一致性通过区域，非遮挡近似参考）
5. `inconsistent_diag`：`valid & ~visible_consistent_diagnostic`（遮挡/边缘高难区域）

---

## 5. 输出产物

每次运行会在 `--output-dir` 下生成：
- `summary.json`：完整运行配置、各模型在 5 个掩码区域上的汇总精度、耗时与显存统计；
- `<model_name>_per_view.csv`：每个模型逐视角的详细指标与耗时，便于定位困难场景与角度；
- `comparison.md`：多模型横向对比 Markdown 报告（可直接用于汇报）；
- `vis/<model_name>/`（当 `--save-vis K > 0`）：误差最大的 Top-K 视角可视化拼图（左图 / 真值视差 / 预测视差 / 绝对误差热力图）。
