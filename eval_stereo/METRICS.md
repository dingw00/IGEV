# 双目匹配测评指标说明

本文档说明 `eval_stereo` 测评框架中输出表格所涉及的各项视差与深度误差指标，所有指标均**越低越好**。

---

## 1. 视差误差指标（单位：px 或 %）

设有效掩码内的像素数为 $N$，第 $i$ 个像素的预测视差为 $d_i^{\text{pred}}$，真值视差为 $d_i^{\text{gt}}$，单像素绝对误差为 $e_i = |d_i^{\text{pred}} - d_i^{\text{gt}}|$。

### 1.1 EPE（End-Point Error，视差 MAE）

有效像素上的**平均绝对视差误差**（在双目匹配中，视差的 MAE 就是 EPE）：

$$\text{EPE} = \frac{1}{N} \sum_{i=1}^{N} |d_i^{\text{pred}} - d_i^{\text{gt}}|$$

- 纯文本公式：`EPE = mean(|pred - gt|)`
- 单位：**px（像素）**
- 含义：反映整体平均视差偏差。例如 `EPE = 3.5 px`，表示平均每个有效像素与真值相差 3.5 像素。

### 1.2 RMSE（视差均方根误差）

误差先平方、再求平均、最后开根号：

$$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (d_i^{\text{pred}} - d_i^{\text{gt}})^2}$$

- 纯文本公式：`RMSE = sqrt(mean((pred - gt)^2))`
- 单位：**px（像素）**
- 含义：**对大误差（离群飞点）极其敏感**。由于误差经过了平方放大，哪怕只有少量像素出现几十像素的跳变，RMSE 也会远高于 EPE（MAE）。
- 判读技巧：如果 `RMSE >> EPE`，说明模型大部分区域预测尚可，但在局部存在明显的“飞点”或严重误匹配。

### 1.3 Bad-k px（坏点率）

绝对视差误差超过阈值 $k \in \{1, 2, 3, 5\}$ 像素的像素占比：

$$\text{Bad-}k = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(|d_i^{\text{pred}} - d_i^{\text{gt}}| > k) \times 100\%$$

- 纯文本公式：`Bad-k = mean(|pred - gt| > k) * 100%`
- 单位：**%**

### 1.4 D1（D1-all，严重错误像素比例）

沿用 KITTI 双目评测标准，一个像素**同时满足**绝对误差与相对误差两个条件时，记为严重错误像素：

$$|d_i^{\text{pred}} - d_i^{\text{gt}}| > 3\text{ px} \quad \text{且} \quad \frac{|d_i^{\text{pred}} - d_i^{\text{gt}}|}{|d_i^{\text{gt}}|} > 5\%$$

$$\text{D1} = \frac{\text{满足上述条件的像素数}}{N} \times 100\%$$

- 纯文本公式：`D1 = mean((|pred - gt| > 3) & (|pred - gt| / max(|gt|, 1e-6) > 0.05)) * 100%`
- 单位：**%**
- 含义：相比单纯的 `Bad-3px`，D1 对近处大视差区域略放宽（允许不超过 5% 的相对误差），更聚焦于真正影响三维定位的严重误匹配比例。

### 1.5 分位数与极值（Median / P95 / P99 / Max）

- **Median AE**：误差中位数（第 50 百分位），不受极端飞点影响，反映“典型像素”的匹配精度；
- **P95 / P99**：第 95 / 99 百分位误差，反映长尾困难像素的误差水平；
- **Max Error**：单像素最大绝对误差。

---

## 2. 物理深度误差指标（单位：mm，开启 `--eval-depth` 时输出）

在表格中看到的 **Depth MAE (mm)** 和 **Depth RMSE (mm)**，是将视差转换为真实三维距离（毫米）后再计算的 MAE 与 RMSE。

### 2.1 视差转深度

利用每个视角 `metadata.json` 中的相机焦距 $f_x$（像素）和双目基线 $B$（米）：

$$Z_i = \frac{f_x \cdot B \cdot 1000}{d_i}$$

仅在有效掩码内且满足 $d_i^{\text{pred}} > 10^{-3}$、$d_i^{\text{gt}} > 10^{-3}$ 的像素上计算，避免除以零或极小视差导致数值爆炸。

### 2.2 Depth MAE（深度平均绝对误差）

$$\text{Depth MAE} = \frac{1}{M} \sum_{i=1}^{M} |Z_i^{\text{pred}} - Z_i^{\text{gt}}|$$

- 纯文本公式：`Depth MAE = mean(|Z_pred - Z_gt|)`
- 单位：**mm（毫米）**
- 含义：直观反映三维测距的平均绝对误差。例如 `Plant 深度 MAE = 12.8 mm`，表示茶叶冠层区域的平均测距误差约为 1.28 厘米。

### 2.3 Depth RMSE（深度均方根误差）

$$\text{Depth RMSE} = \sqrt{\frac{1}{M} \sum_{i=1}^{M} (Z_i^{\text{pred}} - Z_i^{\text{gt}})^2}$$

- 纯文本公式：`Depth RMSE = sqrt(mean((Z_pred - Z_gt)^2))`
- 单位：**mm（毫米）**
- 含义：对**深度飞点**极度敏感。因为 $Z \propto 1/d$，当某个像素把正常视差误预测成接近 0 的极小值时，计算出的深度会被放大到几米甚至几十米，导致 `Depth RMSE` 飙升（例如前文对比中 IGEV 的 `Plant Depth MAE` 为 44 mm，但 `Depth RMSE` 达 437 mm，正是局部极小视差飞点所致）。

---

## 3. 多视角汇总与掩码说明

### 3.1 多视角汇总规则
- **像素加权平均**：`EPE`、`Bad-k`、`D1`、`Depth MAE` 按各视角的有效像素数加权平均，与全集像素直接拼接计算的结果严格等价；
- **像素加权均方根**：`RMSE`、`Depth RMSE` 按各视角有效像素数对均方误差加权后再开方，同样与全集像素等价；
- **视角均值 / 全局最大**：`Median`、`P95`、`P99` 取各视角均值，`Max` 取全集最大值。

### 3.2 掩码区域约定
所有指标在计算前都会与 `valid.png`（且真值有限）取交集，排除无效的零填充像素，并分 5 个区域独立统计：

| 区域名 | 掩码定义 | 关注重点 |
|---|---|---|
| `all_valid` | `valid` | 整图全部有效像素 |
| `plant` | `valid & left_plant` | **茶叶冠层前景（采摘核心关注指标）** |
| `ground` | `valid & left_ground` | 地面背景（弱纹理区） |
| `consistent_diag` | `valid & visible_consistent_diagnostic` | 左右一致性通过区（非遮挡近似参考） |
| `inconsistent_diag` | `valid & ~visible_consistent_diagnostic` | 遮挡与叶片边缘高难区 |

---

## 4. 一句话速查：怎么看表格？

| 指标 | 单位 | 看什么 |
|---|---|---|
| **EPE / MAE** | px / mm | 整体平均误差水平 |
| **RMSE** | px / mm | 是否有严重离群飞点（越接近 MAE 说明输出越稳） |
| **Median** | px | 排除飞点后的“典型像素”精度 |
| **D1 / Bad-3px** | % | 超过容差的严重误匹配像素占比 |
