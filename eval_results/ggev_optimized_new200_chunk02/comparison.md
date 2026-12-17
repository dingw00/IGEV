# 双目匹配模型测评对比报告

## 数据集子集
- 类型：`tea`
- 路径：`E:\HYKJ\IGEV\data\tea_stereo_250_scenes_20261211_094613`
- 批次：`['new_200']` | 划分：`['test']`
- 场景数：`7` | 视角数：`28`

## 综合性能对比（核心区域：`all_valid` 与 `plant` 茶叶冠层）

| 模型 | 族 | 格式 | 均耗时 (ms) | FPS | All EPE (px) | All Bad3 (%) | All D1 (%) | Plant EPE (px) | Plant Bad3 (%) | Plant D1 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | ggev | onnx | 32183.36 | 0.03 | 5.033 | 31.38 | 24.44 | 3.559 | 23.86 | 16.06 |

## 分掩码区域详细指标

### 区域：`all_valid`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 5.033 | 9.765 | 0.924 | 22.557 | 48.20 | 36.35 | 31.38 | 24.44 |

### 区域：`plant`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 3.559 | 7.995 | 0.745 | 19.060 | 42.62 | 29.32 | 23.86 | 16.06 |

### 区域：`ground`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 11.759 | 15.455 | 12.042 | 26.573 | 73.70 | 68.44 | 65.70 | 62.66 |

### 区域：`consistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 2.663 | 6.996 | 0.502 | 17.106 | 30.55 | 18.51 | 14.78 | 10.90 |

### 区域：`inconsistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 8.864 | 13.055 | 4.843 | 26.250 | 76.75 | 65.20 | 58.21 | 46.33 |
