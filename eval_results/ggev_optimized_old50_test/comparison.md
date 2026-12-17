# 双目匹配模型测评对比报告

## 数据集子集
- 路径：`E:\HYKJ\IGEV\data\tea_stereo_250_scenes_20261211_094613`
- 批次：`['old_50']` | 划分：`['test']`
- 场景数：`7` | 视角数：`28`

## 综合性能对比（核心区域：`all_valid` 与 `plant` 茶叶冠层）

| 模型 | 族 | 格式 | 均耗时 (ms) | FPS | All EPE (px) | All Bad3 (%) | All D1 (%) | Plant EPE (px) | Plant Bad3 (%) | Plant D1 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | ggev | onnx | 33335.06 | 0.03 | 5.146 | 31.65 | 24.82 | 3.592 | 23.88 | 16.07 |

## 分掩码区域详细指标

### 区域：`all_valid`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 5.146 | 9.959 | 0.907 | 23.087 | 47.88 | 36.46 | 31.65 | 24.82 |

### 区域：`plant`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 3.592 | 8.102 | 0.729 | 19.348 | 42.23 | 29.25 | 23.88 | 16.07 |

### 区域：`ground`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 12.259 | 15.898 | 13.023 | 27.128 | 73.75 | 69.47 | 67.24 | 64.86 |

### 区域：`consistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 2.656 | 6.967 | 0.490 | 17.284 | 30.10 | 18.38 | 14.77 | 10.94 |

### 区域：`inconsistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 9.174 | 13.459 | 5.117 | 27.230 | 76.65 | 65.72 | 58.97 | 47.28 |
