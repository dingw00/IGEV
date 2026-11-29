# 验收记录

验收日期：2026-08-06

## ONNX 图

- 文件：`models/GGEV_it32_1280_1024.onnx`
- 大小：154,451,960 bytes
- SHA256：`8b39b0b4f763a75bbb638905bb4c762defe6a55b5faed4a584f0836c0e6bd215`
- ONNX opset：17
- `onnx.checker.check_model`：通过
- 自定义算子域：无，全部为标准 ONNX 算子
- ONNX Runtime Session：加载通过

## C++

- 编译器：MSVC 19.44.35211，x64 Release
- ONNX Runtime C++：1.18.1 GPU 发布包
- OpenCV：4.5.5
- CMake 配置：通过
- C++ 编译：通过
- `--inspect`：通过，节点契约为两个 `[1,3,1024,1280]` 输入和一个 `[1,1,1024,1280]` 输出

## CUDA 实际推理

测试数据：`test_data/HY_Left.png`、`test_data/HY_Right.png`

- 正式模型：32 次迭代
- 输出 shape：`[1,1,1024,1280]`
- 输出 dtype：float32
- NaN/Inf：无
- 视差范围：`40.779354–267.748932 px`
- 单次耗时：`9252.35 ms`（本机单次测试，不含 Session 创建；未 warmup，不代表目标服务器性能）
- 原始输出：`output/cpp_it32.bin`
- 16 位视差图：`output/cpp_it32_u16.png`，数值为 `disparity * 256`
- 可视化：`output/cpp_it32_color.png`

## 新增迭代版本

以下模型均通过 `onnx.checker.check_model`、C++ ONNX Runtime 1.18.1 Session 加载和 CUDA 实际推理：

| 迭代 | opset | 大小（bytes） | CUDA 输出范围（px） | SHA256 |
|---:|---:|---:|---:|---|
| 4 | 18 | 153,976,235 | 39.442–204.548 | `e203ef4d9282fa83b27c266be134c8b585d8dd50bea650402c11139fc94aa411` |
| 8 | 18 | 154,048,215 | 26.031–215.942 | `1a5237e895e0fe81be6f8f0c1cfec0910b103516c8244a97eb8856089878ef78` |
| 16 | 18 | 154,193,226 | 39.655–218.296 | `440df797a507f50031c039618feddb18c1543f228f3a564cd8555755758aa3c3` |

三个版本使用同一对 `HY_Left/HY_Right` 测试图。单次运行结果全部为 `float32 [1,1,1024,1280]`，且无 NaN/Inf。首次运行耗时受 Session 初始化、GPU 频率和缓存影响，因此不将单次数字作为迭代版本的正式性能比较。
