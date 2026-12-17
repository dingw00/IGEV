# 双目匹配模型测评对比报告

## 数据集子集
- 类型：`tea`
- 路径：`E:\HYKJ\IGEV\data\tea_stereo_250_scenes_20261211_094613`
- 批次：`['new_200']` | 划分：`['test']`
- 场景数：`7` | 视角数：`28`

## 综合性能对比（核心区域：`all_valid` 与 `plant` 茶叶冠层）

| 模型 | 族 | 格式 | 均耗时 (ms) | FPS | All EPE (px) | All Bad3 (%) | All D1 (%) | Plant EPE (px) | Plant Bad3 (%) | Plant D1 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | ggev | onnx | 32180.56 | 0.03 | 4.848 | 30.70 | 23.60 | 3.422 | 23.43 | 15.54 |

## 分掩码区域详细指标

### 区域：`all_valid`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 4.848 | 9.476 | 0.902 | 22.119 | 47.64 | 35.75 | 30.70 | 23.60 |

### 区域：`plant`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 3.422 | 7.667 | 0.736 | 18.104 | 42.23 | 28.97 | 23.43 | 15.54 |

### 区域：`ground`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 12.560 | 16.048 | 13.124 | 27.109 | 76.87 | 72.44 | 70.03 | 67.18 |

### 区域：`consistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 2.388 | 6.422 | 0.492 | 15.369 | 29.61 | 17.27 | 13.40 | 9.50 |

### 区域：`inconsistent_diag`

| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ggev_it32_optimized | 8.956 | 13.072 | 5.176 | 26.148 | 77.75 | 66.62 | 59.59 | 47.14 |
