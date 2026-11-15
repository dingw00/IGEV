import argparse
import glob
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from core.igev_stereo import IGEVStereo
from core.utils.utils import InputPadder


class StereoExportWrapper(torch.nn.Module):
    def __init__(self, model, iterations):
        super().__init__()
        self.model = model
        self.iterations = iterations

    def forward(self, image1, image2):
        return self.model(image1, image2, iters=self.iterations, test_mode=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export IGEV-Stereo to ONNX/TensorRT and compare predictions."
    )
    parser.add_argument("--restore_ckpt", default=str(SCRIPT_DIR / "pretrained_models/sceneflow.pth"))
    parser.add_argument("--left_imgs", default=str(SCRIPT_DIR / "demo-imgs/*/im0.png"))
    parser.add_argument("--right_imgs", default=str(SCRIPT_DIR / "demo-imgs/*/im1.png"))
    parser.add_argument("--onnx_output", default=str(SCRIPT_DIR / "converted/igev_stereo_fp32.onnx"))
    parser.add_argument("--engine_output", default=str(SCRIPT_DIR / "converted/igev_stereo.engine"))
    parser.add_argument("--target", choices=("onnx", "all"), default="all")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--input_width", type=int, default=1280, help="Fixed input width in pixels (multiple of 32)")
    parser.add_argument("--input_height", type=int, default=1024, help="Fixed input height in pixels (multiple of 32)")
    parser.add_argument("--batch_size", type=int, default=1, help="Fixed input batch size; validation repeats each pair")
    parser.add_argument("--max_samples", type=int, default=0, help="0 uses every image pair")
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--workspace_gib", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden_dims", nargs="+", type=int, default=[128, 128, 128])
    parser.add_argument("--corr_levels", type=int, default=2)
    parser.add_argument("--corr_radius", type=int, default=4)
    parser.add_argument("--n_downsample", type=int, default=2)
    parser.add_argument("--n_gru_layers", type=int, default=3)
    parser.add_argument("--max_disp", type=int, default=192)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive.")
    if any(size <= 0 or size % 32 for size in (args.input_width, args.input_height)):
        parser.error("--input_width and --input_height must be positive multiples of 32.")
    return args


def find_image_pairs(left_pattern, right_pattern, max_samples):
    left_images = sorted(glob.glob(left_pattern, recursive=True))
    right_images = sorted(glob.glob(right_pattern, recursive=True))
    if not left_images or not right_images:
        raise FileNotFoundError(
            f"No demo images found: left={left_pattern!r}, right={right_pattern!r}"
        )
    if len(left_images) != len(right_images):
        raise ValueError(
            f"Left/right image counts differ: {len(left_images)} vs {len(right_images)}"
        )
    pairs = list(zip(left_images, right_images))
    if max_samples > 0:
        pairs = pairs[:max_samples]
    return pairs


def load_pair(left_path, right_path, device, input_width, input_height, batch_size):
    with Image.open(left_path) as image:
        image1 = image.convert("RGB")
    with Image.open(right_path) as image:
        image2 = image.convert("RGB")
    if image1.size != image2.size:
        raise ValueError(
            f"Stereo pair dimensions differ: {left_path}={image1.size}, "
            f"{right_path}={image2.size}"
        )

    images = [
        np.asarray(image.resize((input_width, input_height), Image.Resampling.BILINEAR), dtype=np.uint8).copy()
        for image in (image1, image2)
    ]
    tensors = [
        torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).repeat(batch_size, 1, 1, 1).float().to(device)
        for image in images
    ]
    padder = InputPadder(tensors[0].shape, divis_by=32)
    padded = padder.pad(*tensors)
    return padded[0].contiguous(), padded[1].contiguous(), padder


def load_model(args, device):
    model_args = SimpleNamespace(
        hidden_dims=args.hidden_dims,
        corr_levels=args.corr_levels,
        corr_radius=args.corr_radius,
        n_downsample=args.n_downsample,
        n_gru_layers=args.n_gru_layers,
        max_disp=args.max_disp,
        mixed_precision=False,
        precision_dtype="float32",
    )
    model = IGEVStereo(model_args)
    checkpoint = torch.load(args.restore_ckpt, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a state_dict or a 'model' state_dict.")
    if checkpoint and all(name.startswith("module.") for name in checkpoint):
        checkpoint = {name.removeprefix("module."): value for name, value in checkpoint.items()}
    model.load_state_dict(checkpoint, strict=True)
    model.to(device).eval()
    return model


def export_onnx(model, example1, example2, output_path, opset, iterations):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = StereoExportWrapper(model, iterations=iterations).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (example1, example2),
            str(output_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["image1", "image2"],
            output_names=["disparity"],
            dynamic_axes=None,
            dynamo=False,
        )
    return output_path


def make_fp16_onnx(fp32_path, fp16_path):
    try:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except ImportError as exc:
        raise RuntimeError(
            "FP16 ONNX conversion needs onnx and onnxruntime-gpu installed."
        ) from exc

    model = onnx.load(str(fp32_path))
    converted = convert_float_to_float16(model, keep_io_types=True)
    fp16_path = Path(fp16_path)
    fp16_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, str(fp16_path))
    return fp16_path


def create_onnx_session(model_path):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "ONNX validation needs ONNX Runtime GPU. Install onnxruntime-gpu."
        ) from exc

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError(
            "ONNX Runtime has no CUDAExecutionProvider; install a CUDA-compatible "
            "onnxruntime-gpu build. CPU fallback is disabled by design."
        )
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CUDAExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime did not select CUDAExecutionProvider.")
    return session


def run_onnx(session, image1, image2):
    outputs = session.run(
        ["disparity"],
        {
            "image1": image1.detach().cpu().numpy(),
            "image2": image2.detach().cpu().numpy(),
        },
    )
    return outputs[0]


def build_tensorrt_engine(onnx_path, engine_path, args):
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise RuntimeError(
            "TensorRT build/validation needs NVIDIA TensorRT Python bindings."
        ) from exc

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse the ONNX graph:\n{errors}")

    config = builder.create_builder_config()
    workspace_bytes = args.workspace_gib * (1 << 30)
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    else:
        config.max_workspace_size = workspace_bytes
    if args.precision == "fp16":
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("This TensorRT device does not report fast FP16 support.")
        config.set_flag(trt.BuilderFlag.FP16)

    expected_shape = (args.batch_size, 3, args.input_height, args.input_width)
    for index in range(network.num_inputs):
        network_input = network.get_input(index)
        if tuple(network_input.shape) != expected_shape:
            raise RuntimeError(
                f"TensorRT input {network_input.name} has shape {tuple(network_input.shape)}; "
                f"expected fixed shape {expected_shape}."
            )

    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(builder, "build_serialized_network"):
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT engine build failed; see TensorRT log above.")
        engine_path.write_bytes(bytes(serialized))
    else:
        engine = builder.build_engine(network, config)
        if engine is None:
            raise RuntimeError("TensorRT engine build failed; see TensorRT log above.")
        engine_path.write_bytes(engine.serialize())
    return engine_path


class TensorRTEngine:
    def __init__(self, engine_path, device):
        import tensorrt as trt

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.device = device
        self.legacy = not hasattr(self.engine, "num_io_tensors")

    def __call__(self, image1, image2):
        inputs = {"image1": image1.contiguous(), "image2": image2.contiguous()}
        stream = torch.cuda.current_stream(self.device)
        if self.legacy:
            bindings = [0] * self.engine.num_bindings
            for name, tensor in inputs.items():
                index = self.engine.get_binding_index(name)
                if tuple(self.engine.get_binding_shape(index)) != tuple(tensor.shape):
                    raise ValueError(f"TensorRT input shape mismatch for {name}: {tuple(tensor.shape)}")
                bindings[index] = tensor.data_ptr()
            for index in range(self.engine.num_bindings):
                if not self.engine.binding_is_input(index):
                    shape = tuple(self.context.get_binding_shape(index))
                    output = torch.empty(shape, device=self.device, dtype=torch.float32)
                    bindings[index] = output.data_ptr()
            if not self.context.execute_async_v2(bindings, stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed.")
        else:
            for name, tensor in inputs.items():
                if tuple(self.engine.get_tensor_shape(name)) != tuple(tensor.shape):
                    raise ValueError(f"TensorRT input shape mismatch for {name}: {tuple(tensor.shape)}")
                self.context.set_tensor_address(name, tensor.data_ptr())
            outputs = []
            for index in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(index)
                if self.engine.get_tensor_mode(name) == self.trt.TensorIOMode.OUTPUT:
                    shape = tuple(self.context.get_tensor_shape(name))
                    dtype = torch.float16 if self.engine.get_tensor_dtype(name) == self.trt.float16 else torch.float32
                    output = torch.empty(shape, device=self.device, dtype=dtype)
                    self.context.set_tensor_address(name, output.data_ptr())
                    outputs.append(output)
            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed.")
            stream.synchronize()
            return outputs[0].float().cpu().numpy()

        stream.synchronize()
        for index in range(self.engine.num_bindings):
            if not self.engine.binding_is_input(index):
                return output.float().cpu().numpy()
        raise RuntimeError("TensorRT engine has no output binding.")


def error_metrics(reference, prediction):
    difference = np.asarray(reference, dtype=np.float64) - np.asarray(prediction, dtype=np.float64)
    absolute = np.abs(difference)
    return float(absolute.max()), float(absolute.mean()), float(np.sqrt(np.mean(difference ** 2)))


def print_table(rows):
    headers = ("Backend", "Image pair", "Max abs", "Mean abs", "RMSE")
    table = [headers]
    table.extend(
        (backend, name, f"{maximum:.6f}", f"{mean:.6f}", f"{rmse:.6f}")
        for backend, name, maximum, mean, rmse in rows
    )
    widths = [max(len(str(row[column])) for row in table) for column in range(len(headers))]
    print("\n" + " | ".join(str(value).ljust(widths[i]) for i, value in enumerate(table[0])))
    print("-+-".join("-" * width for width in widths))
    for row in table[1:]:
        print(" | ".join(str(value).ljust(widths[i]) for i, value in enumerate(row)))


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PyTorch and ONNX-GPU validation.")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must identify a CUDA device, for example cuda:0.")

    pairs = find_image_pairs(args.left_imgs, args.right_imgs, args.max_samples)
    prepared = []
    for left_path, right_path in pairs:
        image1, image2, padder = load_pair(
            left_path, right_path, device, args.input_width, args.input_height, args.batch_size
        )
        prepared.append((left_path, image1, image2, padder))
    model = load_model(args, device)

    print(f"Fixed input shape (NCHW), both images: {(args.batch_size, 3, args.input_height, args.input_width)}")
    print(f"Using {len(prepared)} pair(s); ONNX Runtime provider must be CUDAExecutionProvider.")
    fp32_onnx = Path(args.onnx_output)
    fp32_onnx = export_onnx(
        model, prepared[0][1], prepared[0][2], fp32_onnx, args.opset, args.valid_iters
    )
    onnx_to_run = fp32_onnx
    if args.precision == "fp16":
        fp16_onnx = fp32_onnx.with_name(fp32_onnx.stem.replace("fp32", "fp16") + fp32_onnx.suffix)
        if fp16_onnx == fp32_onnx:
            fp16_onnx = fp32_onnx.with_name(fp32_onnx.stem + "_fp16" + fp32_onnx.suffix)
        onnx_to_run = make_fp16_onnx(fp32_onnx, fp16_onnx)
        print(f"Saved FP32 ONNX: {fp32_onnx}\nSaved FP16 ONNX: {onnx_to_run}")
    else:
        print(f"Saved FP32 ONNX: {fp32_onnx}")

    onnx_session = create_onnx_session(onnx_to_run)
    trt_engine = None
    if args.target == "all":
        trt_engine_path = build_tensorrt_engine(
            fp32_onnx,
            args.engine_output,
            args,
        )
        trt_engine = TensorRTEngine(trt_engine_path, device)
        print(f"Saved TensorRT engine: {trt_engine_path} ({args.precision})")

    rows = []
    with torch.inference_mode():
        for left_path, image1, image2, padder in prepared:
            torch_output = model(image1, image2, iters=args.valid_iters, test_mode=True)
            reference = padder.unpad(torch_output.float()).cpu().numpy()
            name = Path(left_path).parent.name

            onnx_output = run_onnx(onnx_session, image1, image2)
            onnx_output = padder.unpad(torch.from_numpy(onnx_output).to(device).float())
            rows.append(("ONNX-GPU", name, *error_metrics(reference, onnx_output.cpu().numpy())))

            if trt_engine is not None:
                trt_output = trt_engine(image1, image2)
                trt_output = padder.unpad(torch.from_numpy(trt_output).to(device).float())
                rows.append(("TensorRT-" + args.precision.upper(), name,
                             *error_metrics(reference, trt_output.cpu().numpy())))

    print(f"Reference: PyTorch FP32, iterations={args.valid_iters}")
    print_table(rows)


if __name__ == "__main__":
    main()