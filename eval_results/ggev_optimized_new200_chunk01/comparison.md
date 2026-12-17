# 双目匹配模型测评对比报告

## 数据集子集
- 类型：`tea`
- 路径：`E:\HYKJ\IGEV\data\tea_stereo_250_scenes_20261211_094613`
- 批次：`['new_200']` | 划分：`['test']`
- 场景数：`7` | 视角数：`28`

## 综合性能对比（核心区域：`all_valid` 与 `plant` 茶叶冠层）

| 模型 | 族 | 格式 | 均耗时 (ms) | FPS | All EPE (px) | All Bad3 (%) | All D1 (%) | Plant EPE (px) | Plant Bad3 (%) | Plant D1 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | ggev | onnx | 454358.84 | 0.00 | 4.963 | 30.99 | 24.17 | 3.661 | 24.20 | 16.55 |

## 分掩码区域详细指标

### 区域：`all_valid`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 4.963 | 9.700 | 0.908 | 22.440 | 47.84 | 35.97 | 30.99 | 24.17 |

### 区域：`plant`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 3.661 | 8.188 | 0.754 | 19.480 | 42.96 | 29.67 | 24.20 | 16.55 |

### 区域：`ground`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 10.777 | 14.659 | 10.311 | 25.995 | 69.68 | 64.15 | 61.33 | 58.21 |

### 区域：`consistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 2.622 | 6.930 | 0.504 | 16.755 | 30.52 | 18.36 | 14.60 | 10.75 |

### 区域：`inconsistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 8.767 | 12.998 | 4.755 | 26.416 | 76.00 | 64.60 | 57.64 | 45.98 |
