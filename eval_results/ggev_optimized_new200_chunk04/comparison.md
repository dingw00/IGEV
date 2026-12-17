# 双目匹配模型测评对比报告

## 数据集子集
- 类型：`tea`
- 路径：`E:\HYKJ\IGEV\data\tea_stereo_250_scenes_20261211_094613`
- 批次：`['new_200']` | 划分：`['test']`
- 场景数：`7` | 视角数：`28`

## 综合性能对比（核心区域：`all_valid` 与 `plant` 茶叶冠层）

| 模型 | 族 | 格式 | 均耗时 (ms) | FPS | All EPE (px) | All Bad3 (%) | All D1 (%) | Plant EPE (px) | Plant Bad3 (%) | Plant D1 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | ggev | onnx | 29567.56 | 0.03 | 4.883 | 30.98 | 23.91 | 3.534 | 23.83 | 15.89 |

## 分掩码区域详细指标

### 区域：`all_valid`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 4.883 | 9.547 | 0.909 | 22.132 | 47.86 | 36.03 | 30.98 | 23.91 |

### 区域：`plant`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 3.534 | 7.928 | 0.745 | 18.886 | 42.67 | 29.41 | 23.83 | 15.89 |

### 区域：`ground`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 11.304 | 15.025 | 11.513 | 25.914 | 72.52 | 67.50 | 64.98 | 62.07 |

### 区域：`consistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 2.537 | 6.754 | 0.496 | 16.092 | 29.97 | 17.91 | 14.17 | 10.30 |

### 区域：`inconsistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 8.657 | 12.821 | 4.755 | 25.872 | 76.64 | 65.17 | 58.02 | 45.81 |
