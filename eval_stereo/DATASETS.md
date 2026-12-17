# 双目立体匹配外部测评数据集参考

除自建仿真茶叶数据集（`data/tea_stereo_250_scenes_*`）外，以下 4 个公开双目数据集均带视差真值（Disparity GT），可用于补充户外光照及通用零样本泛化测评。

## 横向对比

| 数据集 | 类型 | 场景特点 | 推荐评测规模 | 分辨率 | 真值格式与精度 | 体积 | 核心指标 |
|---|---|---|---|---|---|---|---|
| **TartanAir (`seasonsforest`)** | 仿真 | 户外四季森林、植被、逆光/树影 | 可抽样 20–200 对 | 640×480 | 合成深度 `.npy` 换算视差（100% 稠密） | ~2.1 GB | EPE / Bad-3px / D1 |
| **ETH3D (Train)** | 真实 | 室内 + 户外树林/地形/庭院 | 27 对 | ~940×490 | 激光扫描 `.pfm` + 非遮挡掩码 | ~28 MB | **Bad-1px** / EPE |
| **Middlebury Eval3-H** | 真实 | 高分辨率精细物体、复杂遮挡与大视差 | 15 对 | ~1400×1000 | 结构光 `.pfm` + 非遮挡掩码 | ~160 MB | **Bad-2px** / EPE |
| **KITTI 2015 (Train)** | 真实 | 户外道路、强日照与阴影 | 200 对 | 1242×375 | LiDAR 稀疏 16-bit PNG | ~1.5 GB | **D1-all** / EPE |

## 简要说明

1. **TartanAir — `seasonsforest`**（`sairlab.org/tartanair`）
   - CMU 户外自然林地仿真数据集，固定内参 `fx=320, B=0.25m`（`disp = 80.0 / depth`），适合补充户外大景深、树影和复杂植被光照测试。
2. **ETH3D Two-View Stereo**（`eth3d.net/datasets`）
   - 体积仅 ~28 MB，包含树林/地形等真实户外场景，立体匹配领域通用零样本基准（论文通常直接在 27 对 training 集上评测）。
3. **Middlebury Eval3-H**（`vision.middlebury.edu/stereo/submit3`）
   - Half 分辨率（`~1400×1000`）最接近 `1280×1024` 模型输入，适合考验高分辨率下的精细边缘与遮挡恢复能力。
4. **KITTI 2015**（KITTI Stereo Benchmark）
   - 真实户外车载道路场景，适合验证强阳光与大视差下的鲁棒性，但真值较稀疏、视角与近景作物差异较大。

