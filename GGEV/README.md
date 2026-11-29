# GGEV ONNX + C++ 推理包

这个目录是独立的新交付目录，流程参考了 `FFLONET/FFLONet_onnx`：固定迭代次数、将左右图作为两个 ONNX 输入，并用 ONNX Runtime 运行。GGEV 额外包含 NATTEN 邻域注意力、几何编码体和非整除自适应池，因此 `export.py` 中提供了等价的标准 ONNX 算子实现。

## 已交付内容

```text
GGEV_ONNX_CPP/
├── models/GGEV_it4_1280_1024.onnx   # 4 次迭代
├── models/GGEV_it8_1280_1024.onnx   # 8 次迭代
├── models/GGEV_it16_1280_1024.onnx  # 16 次迭代
├── models/GGEV_it32_1280_1024.onnx  # 32 次迭代
├── test_data/HY_Left.png             # 1280x1024 测试左图
├── test_data/HY_Right.png            # 1280x1024 测试右图
├── cpp/CMakeLists.txt                 # Windows/Linux CMake 工程
├── cpp/main.cpp                       # ONNX Runtime C++ 推理
├── tools/verify_onnx.py               # 图检查与 Python 推理
├── export.py                          # 可复现导出脚本
└── model_info.json                    # 模型输入输出契约
```

模型契约：

| 节点 | dtype | shape | 含义 |
|---|---|---|---|
| `leftImage` | float32 | `[1,3,1024,1280]` | RGB、NCHW、数值 0–255 |
| `rightImage` | float32 | `[1,3,1024,1280]` | RGB、NCHW、数值 0–255 |
| `disparity` | float32 | `[1,1,1024,1280]` | 左图坐标系视差，单位像素 |

归一化已经在模型内部。不要在 C++ 中再次除以 255 或做 mean/std。四个图均为固定尺寸、固定 batch 模型，迭代次数分别固定为 4、8、16、32，不接受其他尺寸。C++ 代码无需修改，只需替换模型路径。

新增的 `it4/it8/it16` 使用同一导出脚本重新生成，均为 opset 18；原正式 `it32` 为 opset 17。ONNX Runtime C++ 1.18.1 已实际成功加载并运行这些模型。

## 1. 检查 ONNX

在仓库根目录执行：

```powershell
python GGEV_ONNX_CPP/tools/verify_onnx.py
```

这一步运行 ONNX checker、打印 SHA256、opset、输入输出和自定义算子域。若要实际推理：

```powershell
python GGEV_ONNX_CPP/tools/verify_onnx.py --run --provider cuda
```

CUDA Provider 必须与本机 CUDA/cuDNN 版本匹配；脚本不会静默退回 CPU。CPU 可以运行，但该网络较大，速度会很慢。

## 2. Windows 编译 C++

需要：Visual Studio 2022、CMake、OpenCV，以及解压后的 ONNX Runtime C/C++ 发布包。当前机器可直接使用以下路径：

```powershell
cmake -S GGEV_ONNX_CPP/cpp -B GGEV_ONNX_CPP/build -G "Visual Studio 17 2022" -A x64 `
  -DONNXRUNTIME_ROOT="C:/onnxruntime-win-x64-gpu-1.18.1" `
  -DOpenCV_DIR="C:/opencv455/opencv/build/x64/vc15/lib"
cmake --build GGEV_ONNX_CPP/build --config Release
```

CMake 会把 ONNX Runtime 和 OpenCV DLL 复制到可执行文件旁边。先只检查模型契约：

```powershell
GGEV_ONNX_CPP/build/Release/ggev_onnx.exe --inspect `
  GGEV_ONNX_CPP/models/GGEV_it32_1280_1024.onnx
```

例如切换为 8 轮模型，只需要把路径改为：

```powershell
GGEV_ONNX_CPP/models/GGEV_it8_1280_1024.onnx
```

若只想构建小体积 EXE，不复制较大的 CUDA Provider DLL，可在配置命令追加
`-DGGEV_COPY_RUNTIME_DLLS=OFF`，并在运行时把 ONNX Runtime/OpenCV 的 `bin` 或 `lib` 加入 `PATH`。

本机现有 ORT 1.18.1 运行 GPU 还需要其匹配的 CUDA 12/cuDNN 8 动态库。当前机器已验证可用的临时 PATH 配置为：

```powershell
$env:Path = "C:/python3.11/Lib/site-packages/torch/lib;C:/cudnn-windows-x86_64-8.9.7.29_cuda11-archive/bin;C:/onnxruntime-win-x64-gpu-1.18.1/lib;C:/opencv455/opencv/build/x64/vc15/bin;$env:Path"
```

GPU 推理：

```powershell
GGEV_ONNX_CPP/build/Release/ggev_onnx.exe `
  GGEV_ONNX_CPP/models/GGEV_it32_1280_1024.onnx `
  GGEV_ONNX_CPP/test_data/HY_Left.png `
  GGEV_ONNX_CPP/test_data/HY_Right.png `
  GGEV_ONNX_CPP/output/disp `
  --cuda --device 0 --warmup 1 --runs 3
```

CPU 调试时把 `--cuda` 换成 `--cpu`。若 CUDA Provider 的 DLL 依赖不匹配，程序会明确报 ONNX Runtime 错误，不会自动回退。

输出文件：

- `disp.bin`：原始 `float32[1024][1280]`，逐行存储；
- `disp_u16.png`：16 位视差，像素值等于 `disparity * 256`；
- `disp_color.png`：仅用于观察的伪彩色图。

## 3. Linux 编译 C++

安装 OpenCV 开发包，并下载与服务器 CUDA/cuDNN 匹配的 ONNX Runtime GPU C/C++ 发布包：

```bash
cmake -S GGEV_ONNX_CPP/cpp -B GGEV_ONNX_CPP/build \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime-linux-x64-gpu \
  -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4
cmake --build GGEV_ONNX_CPP/build -j
export LD_LIBRARY_PATH=/opt/onnxruntime-linux-x64-gpu/lib:$LD_LIBRARY_PATH
./GGEV_ONNX_CPP/build/ggev_onnx --inspect \
  GGEV_ONNX_CPP/models/GGEV_it32_1280_1024.onnx
```

推理命令参数与 Windows 相同。

## 4. 重新导出

导出依赖 GGEV 的 PyTorch 环境、原始权重和 CUDA。默认读取仓库中的 `pretrained_models/ggev/sceneflow.pth`，并覆盖本目录的正式模型：

```powershell
python GGEV_ONNX_CPP/export.py --iters 32 --height 1024 --width 1280 --check_onnx
```

导出脚本将下列 GGEV 特有部分转换为标准 ONNX：

- NATTEN `na2d_av`：用固定窗口的 Gather/Mul/Add 表达；
- group-wise correlation volume：避免原实现的原地切片赋值；
- geometry encoding volume：使用可导出的 `GridSample` 路径；
- `AdaptiveAvgPool2d(7)`：按固定输入形状展开为 Slice/ReduceMean；
- `FloatFunctional.add`：替换为普通浮点 Add；
- 可选 implicit-GEMM 大核卷积：导出时强制使用标准 `Conv`。

重新导出后应再次执行 `tools/verify_onnx.py`，并在目标 C++ 机器上先运行 `--inspect`，再运行实际双目图。

## 5. 本次验收结果

详见 `VERIFICATION.md`。正式 `it32` 模型已经通过 ONNX checker、C++ 编译、C++ 模型加载和 CUDA 实际推理，不只是生成了一个未经运行的 ONNX 文件。

## 图像尺寸注意事项

C++ 示例故意拒绝自动 resize，因为水平缩放会改变视差的像素尺度。如果相机输出不是 1280x1024，应先完成双目标定与校正，再按相同水平比例缩放左右图；推理后若映射回原宽度，视差也必须乘以 `原始宽度 / 1280`。生产环境更建议按实际相机分辨率重新导出固定尺寸模型。
