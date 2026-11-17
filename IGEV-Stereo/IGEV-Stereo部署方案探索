#### ONNX/TensorRT 导出模型的速度与精度评测
    
测试设备：笔记本
- Intel® Core™ Ultra 9 185H（16 核 22 线程）
- NVIDIA GeForce RTX™ 4060 Laptop。

<table>
    <thead>
        <tr><th>Model</th><th>Latency (ms)</th><th>FPS</th></tr>
    </thead>
    <tbody>
        <tr><td>igev_stereo_fp32.onnx</td><td>2271.31</td><td>0.44</td></tr>
        <tr><td>igev_stereo_fp32_compact.onnx</td><td>2292.82</td><td>0.44</td></tr>
        <tr><td>igev_stereo_mixed_spx.onnx</td><td>2254.89</td><td>0.44</td></tr>
        <tr><td>igev_stereo_fp16.onnx</td><td>3644.48</td><td>0.27</td></tr>
        <tr><td>igev_stereo_fp32_opt0.engine</td><td>7180.76</td><td>0.14</td></tr>
        <tr>
            <td style="color: red"><strong>igev_stereo_mixed_spx.engine</strong></td>
            <td style="color: red"><strong>1667.77</strong></td>
            <td style="color: red"><strong>0.60</strong></td>
        </tr>
        <tr><td>igev_stereo_fp16.engine</td><td><strong>545.22</strong></td><td>1.83</td></tr>
    </tbody>
</table>

<table>
    <thead>
        <tr><th>Model</th><th>Max abs</th><th>Mean abs</th><th>RMSE</th></tr>
    </thead>
    <tbody>
        <tr><td>igev_stereo_fp32.onnx</td><td>0.743538</td><td>0.000069</td><td>0.003410</td></tr>
        <tr><td>igev_stereo_fp32_compact.onnx</td><td>0.573944</td><td>0.000049</td><td>0.001899</td></tr>
        <tr>
            <td><strong>igev_stereo_mixed_spx.onnx</strong></td>
            <td><strong>1.094353</strong></td>
            <td><strong>0.000141</strong></td>
            <td><strong>0.002252</strong></td>
        </tr>
        <tr><td>igev_stereo_fp16.onnx</td><td style="color: red"><strong>43.811874</strong></td><td>0.040088</td><td>0.155421</td></tr>
        <tr><td>igev_stereo_fp32_opt0.engine</td><td>0.692444</td><td>0.000044</td><td>0.002153</td></tr>
        <tr>
            <td><strong>igev_stereo_mixed_spx.engine</strong></td>
            <td><strong>0.755974</strong></td>
            <td><strong>0.000323</strong></td>
            <td><strong>0.003666</strong></td>
        </tr>
        <tr><td>igev_stereo_fp16.engine</td><td><strong>43.593124</strong></td><td>0.139501</td><td>0.264827</td></tr>
    </tbody>
</table>

#### 部署瓶颈

IGEV-Stereo 的 PyTorch 双目匹配模型转换为 TensorRT engine 后，engine 文件约 **6.4 GB**，在 **8 GB 显存**的 NVIDIA 4060 上，运行时显存余量不足，难以部署。

#### 解决方案探索

1. **降低 TensorRT 构建优化等级** 
    
    TensorRT 默认构建优化等级为 `builderOptimizationLevel=3`。
    
    - 将优化等级降为 **0** 时，engine 约 **91 MB**，但单帧推理延迟高达 **7180.76 ms**，不可行。
    - 优化等级为 **1** 时，TRT engine 约 **6.4 GB**，仍不可行。
2. **FP16 精度方案**
    
    采用 FP16 后，TRT engine 推理延迟仅 **545.22 ms**，但相对 PyTorch FP32 参考模型，ONNX/TRT 的 FP16 模型局部误差明显增大 （Max abs=**43.593124**）。可能原因是 **FP16 舍入/精度损失经 GRU 迭代 refinement 累积**。
    
3. **混合精度方案**
    
    采用混合精度：仅 `spx_2_gru`、`spx_gru` 模块使用 FP16，其他模块保持 FP32。混合精度构建的 TRT engine 约 **4.6 GB**，推理延迟 **1667.77 ms**，最大误差约 0.76 px，可行。目前来看，这是在可接受精度下推理最快的 TRT 方案。
    
4. **大型零常量压缩与常量去重**
    
    IGEV-Stereo 的 ONNX 模型中包含 **128 份**形状为 `[81920, 1, 9, 1]` 的 FP32 零常量 initializer（即 `256×320` 个特征位置、每处 9 个采样点），总数据大小 128 * 2.8125 MiB = **360 MiB**
    
    若 ONNX 文件中仅保存形状和一个零值，并通过`ConstantOfShape`在运行时生成零张量，则 ONNX 模型大小可从 **408.802 MiB** 压缩至 **48.557 MiB**；实测运行速度与精度基本不受影响。
    
    但是，TensorRT 在构建 engine 时会重新展开该零张量，最终生成的 engine 仍约为 **6.4 GB**，因此该方案对于 TRT 部署不可行。
    
5. **ONNX 模型推理** 
    
    本次测试中，FP32 与混合精度 ONNX 模型的推理延迟均在 **2250–2300 ms** 区间。混合精度 ONNX 模型未带来明显性能提升，但整体上 ONNX 模型仍具备部署可行性。

```mermaid
%% 对比实测优化、精度与常量压缩方案，并汇总部署决策。
flowchart LR
    P["问题：TRT engine 约 6.4 GB，8 GB 显存 NVIDIA RTX 4060 运行时余量不足，难以部署"]

    P --> A["1. 降低 TensorRT 构建优化等级"]
    A --> A1["level 0：engine 大小约 91 MB，但延迟高达 7180.76 ms ❌"]
    A --> A2["level 1：engine 约 6.4 GB，仍过大 ❌"]

    P --> B["2. FP16 精度方案"]
    B --> B1["延迟 545.22 ms， 速度可行 ✅<br/> 但 Max abs=43.59， 局部误差过大 ❌"]

    P --> C["3. 混合精度方案"]
    C --> C1["spx_2_gru、spx_gru 用 FP16，其余保持 FP32，构建 engine 约 4.6 GB，延迟 1667.77 ms，最大误差约 0.76 px，可接受精度下最快 ✅"]

    P --> D["4. 大型零常量压缩与常量去重"]
    D --> D1["ONNX 由 408.802 MiB 压缩至 48.557 MiB，速度与精度基本不受影响 ✅"]
    D --> D2["TensorRT 构建时会重新展开零张量，engine 大小仍约 6.4 GB，对 TRT 部署无效 ❌"]

    P --> E["5. ONNX 模型推理"]
    E --> E1["FP32 与混合精度延迟均约 2250–2300 ms<br/>混合精度未明显提速，但 ONNX 路线可行 ✅"]

    C1 --> F["结论与下一步"]
    E1 --> F
    F --> F1["导出混合精度模型 igev_stereo_mixed_spx.onnx<br/>导出零常量压缩/去重后的 igev_stereo_fp32_compact.onnx，在工控机上转换为 TensorRT engine 尝试部署"]
```

    
#### 注意事项：关闭 TF32 加速

ONNX Runtime 和 TensorRT 在 NVIDIA GPU 上默认启用 **TF32 加速**，会降低 FP32 矩阵乘法/卷积的有效精度，引入数值偏差。在 IGEV-Stereo 上，迭代 refinement 会累积误差，亚像素插值在平坦/弱纹理区域对小误差敏感并可能放大，最终可造成约 **7 px 的局部视差偏差**。

因此，构建 TensorRT engine 时需指定 `--noTF32`；使用 ONNX Runtime 部署 ONNX 模型时，也需关闭 TF32：

```python
# 创建 CUDA-only ONNX Runtime 会话，并关闭 TF32 以便按 FP32 精度评估。
session = ort.InferenceSession(
    str(model_path), sess_options=options,
    providers=[("CUDAExecutionProvider", {"use_tf32": "0"})],
)
```

```bash
# 禁用 TF32、跳过构建后的推理，并指定 TensorRT builder 优化等级 1。
trtexec --onnx=igev_stereo_fp32_compact.onnx \
    --saveEngine=igev_stereo_fp32_opt1.engine \
    --noTF32 --skipInference --builderOptimizationLevel=1
```

#### 结论

可导出混合精度 ONNX 模型 `igev_stereo_mixed_spx.onnx`，以及经大型零常量压缩/去重后的 ONNX 模型 `igev_stereo_fp32_compact.onnx`，并尝试在工控机上将其转换为 TensorRT engine。