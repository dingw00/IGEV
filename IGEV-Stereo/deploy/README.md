# Stereo deployment

The existing `IGEVStereoMatcherONNX` and `IGEVStereoMatcherTRT` interfaces
support both FFLO-Net and IGEV-Stereo. Copy `StereoMatcher.cpp`,
`StereoMatcher.h` and `StereoModelIO.h` into the terminal application's existing
matcher directory. Register the exported model path in the application's
existing stereo model choices.

Generate an IGEV-Stereo model using the existing conversion script, for example:

```sh
# 导出并验证 FP32 ONNX，再调用 trtexec 构建 TensorRT engine。
cd IGEV-Stereo
python convert_model.py --target all --precision fp32 --batch_size 1 \
  --input_width 1280 --input_height 1024
```

The script requires CUDA PyTorch, ONNX, ONNX Runtime GPU, and `trtexec` on
`PATH`. It exports ONNX, builds the TensorRT engine by running
`trtexec --onnx=... --saveEngine=...`, then compares both backends with
PyTorch. TensorRT Python bindings are required for the in-script engine
accuracy check. The engine must be built for the target GPU and TensorRT
environment. The matcher also accepts an FP16 TensorRT engine built from the
FP32 ONNX, provided its input and output tensors remain FP32.

ONNX export defaults to opset 18 with constant folding enabled, inputs named
`leftImage` / `rightImage`, and output named `disparity`. The Python evaluator
also accepts older models with `image1` / `image2` inputs. Existing ONNX and
TensorRT files are unchanged until explicitly regenerated.

Use `--from_onnx` to select the ONNX input for TensorRT. Its default is
`converted_models/igev_stereo_fp32.onnx` or `converted_models/igev_stereo_fp16.onnx`, depending
on `--precision`. For `--target trt`, an existing file is used directly; if it
does not exist, the script exports the required ONNX model first. For example:

```sh
# 直接从已存在的 FP32 ONNX 构建 engine。
python convert_model.py --target trt --precision fp32 \
  --from_onnx converted_models/igev_stereo_fp32.onnx
```

`evaluate_model.py --model NAME` searches `converted_models/NAME` first. If it
is not present there, the evaluator falls back to the supplied relative path
(from the current directory or the script directory) or the supplied absolute
path. `--model` is required; for example, pass
`--model igev_stereo_fp32.onnx` to select the default FP32 model by name.

### Optional ONNX constant optimization

`--onnx_compact_constants` is disabled by default. When enabled, it replaces
FP32 all-positive-zero `Constant` tensors of at least 1 MiB with
`ConstantOfShape`, storing only an INT64 shape and one FP32 zero. It also
deduplicates identical constant nodes. Weights, computation precision, image
dimensions and iteration count are unchanged. Negative zero is preserved.
The optimized model is checked before saving; the script prints node counts
and ONNX file sizes before and after optimization.

To export an optimized FP32 ONNX as `converted_models/igev_stereo_fp32_optimized.onnx`:

```sh
# 导出 FP32 模型后压缩大零常量，并保存为 *_optimized.onnx。
python convert_model.py --target onnx --precision fp32 \
  --onnx_compact_constants
```

For new exports, optimization runs after precision conversion and saves an
adjacent `*_optimized.onnx` copy. Names already ending in `_optimized.onnx`
are used directly, without appending the suffix again. Validation and TRT
builds use the optimized output. For `--target trt` with an existing ONNX,
the same naming rule applies; an unsuffixed source is not modified. For example:

```sh
# 先压缩已有 ONNX，再用压缩后的图构建指定名称的 engine。
python convert_model.py --target trt --precision fp32 \
  --from_onnx converted_models/igev_stereo_fp32.onnx \
  --engine_output converted_models/igev_stereo_fp32_optimized.engine \
  --onnx_compact_constants
```

TensorRT builds still use `--skipInference` and exit after saving the engine.
Smaller ONNX files do not guarantee smaller TensorRT engines or lower runtime
memory use: the backend may fold generated zeros back into constant buffers.
Run the constant-optimization regression tests from `IGEV-Stereo` with
`python -m unittest discover -s tests -p 'test_onnx_constants.py'`.

After loading weights, export uses `eval()` and `freeze_bn()`, with two FP32
random inputs on the selected CUDA device. Their default shape is
`1 x 3 x 1024 x 1280`, configurable through the batch and image size arguments;
inputs are replicate-padded to multiples of 32. Real image pairs are still
required for the subsequent comparison against PyTorch, not for tracing.

For ONNX `--precision fp16`, GridSample stays FP32 so ONNX Runtime can use
its CUDA kernel; other eligible operators use FP16 and model I/O stays FP32.
The converter merges identical shared-input Cast nodes, sorts the graph, and
checks ONNX validity before saving. Conversion validation and evaluation keep
CPU fallback disabled and log detailed node placement. A successful strict
session must place all graph nodes on CUDA, even if `get_providers()` also
lists the automatically registered CPU provider.

The Python conversion and evaluation scripts disable CUDA TF32 and enable
ONNX Runtime's deterministic compute option for their sessions. These settings
may affect inference speed and do not guarantee bit-identical output for every
operator. They do not change the separate C++ matcher or TensorRT engines.

Both input images must be BGR `CV_8UC3`, with equal dimensions. The matcher
converts them to RGB FP32 NCHW in the 0-255 range and replicate-pads them to a
multiple of 32. The export has fixed batch and image dimensions: use batch 1,
and select export dimensions equal to the **padded** camera dimensions. The
matcher does not resize images. The returned `CV_32FC1` disparity is unpadded
and measured in pixels. Supported input names are `leftImage` / `rightImage`
and `image1` / `image2`; the output must be named `disparity`.

Run the dependency-free I/O checks from the repository root:

```sh
# 编译并运行不依赖 CUDA/TensorRT 的模型 I/O 参数检查。
g++ -std=c++17 -Wall -Wextra -Werror IGEV-Stereo/deploy/tests/stereo_model_io_test.cpp -o /tmp/stereo_model_io_test
/tmp/stereo_model_io_test
```