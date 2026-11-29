# GGEV ONNX 性能优化说明

`optimized/` 中的 4、8、16、32 轮模型是面向 ONNX Runtime CUDA 的 FP32 优化版，输入输出契约与 `models/` 中的原模型完全相同，C++ 代码无需修改。

## 做了什么

1. 将 NATTEN `na2d_av` 导出中的大型 `Gather` 改写为等价的定长 `Slice` 窗口，避免 GTX 1650 上单个 Gather 节点的大量耗时。
2. 将符合 `kernel=4, stride=2, padding=1` 的二维转置卷积精确改写为低分辨率普通卷积加 `PixelShuffle`。
3. 保持 FP32；本机 GTX 1650 实测整图 FP16 转换版因 Cast/Memcpy 和硬件特性反而更慢，因此未交付。

16 轮模型在相同 C++、ORT CUDA、GPU 和 1280x1024 输入下的两组交叉单次测试：

| 测试 | 原模型 | 优化模型 | 提升 |
|---|---:|---:|---:|
| A | 7529 ms | 7106 ms | 5.6% |
| B | 6872 ms | 6343 ms | 7.7% |
| 平均 | 7201 ms | 6725 ms | 6.6% |

GPU 温度、频率和 cuDNN 算法选择会导致绝对时间波动，建议在最终部署机上使用相同 `--warmup`/`--runs` 复测。优化版与原版输出的实测 MAE 约为 `0.0001 px`。

## C++ 运行

```powershell
GGEV_ONNX_CPP/build/Release/ggev_onnx.exe `
  GGEV_ONNX_CPP/optimized/GGEV_it16_1280_1024_optimized_fp32.onnx `
  GGEV_ONNX_CPP/test_data/HY_Left.png `
  GGEV_ONNX_CPP/test_data/HY_Right.png `
  GGEV_ONNX_CPP/output/disp_optimized `
  --cuda --device 0 --warmup 1 --runs 3
```

## 重新导出

```powershell
python GGEV_ONNX_CPP/export.py `
  --iters 16 --height 1024 --width 1280 --opset 18 `
  --natten_impl slice --deconv2d_impl phase_conv `
  --skip_natten_check --check_onnx `
  --output GGEV_ONNX_CPP/optimized/GGEV_it16_1280_1024_optimized_fp32.onnx
```

`--skip_natten_check` 只跳过导出前的重复随机单元测试；Slice 实现、转置卷积改写和最终 ONNX 均已分别做过数值等价性与 `onnx.checker` 验证。
