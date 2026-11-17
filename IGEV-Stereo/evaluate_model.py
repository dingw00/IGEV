import argparse
import gc
import glob
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from convert_model import (  # noqa: E402
    TensorRTEngine,
    create_onnx_session,
    error_metrics,
    load_model,
    load_pair,
    onnx_input_names,
    run_onnx,
)


def resolve_model_path(model_value):
    """优先在 converted_models 按文件名查找，再回退到输入的相对或绝对路径。"""
    requested_path = Path(model_value).expanduser()
    model_directory = SCRIPT_DIR / "converted_models"
    candidates = [model_directory / requested_path.name]
    if not requested_path.is_absolute():
        candidates.append(model_directory / requested_path)
    candidates.append(requested_path)
    if not requested_path.is_absolute():
        candidates.append(SCRIPT_DIR / requested_path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Model file not found: {model_value}. Searched: {searched}")


def parse_args():
    """解析评估模式和必填模型列表，并验证模型路径及尺寸参数。"""
    parser = argparse.ArgumentParser(
        description="Benchmark one or more exported IGEV-Stereo models."
    )
    parser.add_argument("--speed", action="store_true", help="measure inference latency")
    parser.add_argument("--accuracy", action="store_true", help="compare output with PyTorch FP32")
    parser.add_argument(
        "--model",
        nargs="+",
        required=True,
        help="one or more ONNX/engine model paths",
    )
    parser.add_argument("--restore_ckpt", default=str(SCRIPT_DIR / "pretrained_models/sceneflow.pth"))
    parser.add_argument("--left_imgs", default=str(SCRIPT_DIR / "demo-imgs/*/im0.png"))
    parser.add_argument("--right_imgs", default=str(SCRIPT_DIR / "demo-imgs/*/im1.png"))
    parser.add_argument("--input_width", type=int, default=1280)
    parser.add_argument("--input_height", type=int, default=1024)
    parser.add_argument("--max_samples", type=int, default=0, help="0 uses every matching image pair")
    parser.add_argument("--warmup", type=int, default=2, help="warmup inference calls for --speed")
    parser.add_argument("--iterations", type=int, default=5, help="timed calls for --speed")
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden_dims", nargs="+", type=int, default=[128, 128, 128])
    parser.add_argument("--corr_levels", type=int, default=2)
    parser.add_argument("--corr_radius", type=int, default=4)
    parser.add_argument("--n_downsample", type=int, default=2)
    parser.add_argument("--n_gru_layers", type=int, default=3)
    parser.add_argument("--max_disp", type=int, default=192)
    args = parser.parse_args()

    if not args.speed and not args.accuracy:
        parser.error("Select at least one mode: --speed and/or --accuracy.")
    model_paths = []
    for model_value in args.model:
        try:
            model_path = resolve_model_path(model_value)
        except FileNotFoundError as error:
            parser.error(str(error))
        if model_path.suffix.lower() not in (".onnx", ".engine"):
            parser.error(f"Unsupported model type: {model_path}. Use .onnx or .engine.")
        model_paths.append(model_path)
    args.model = model_paths
    if any(size <= 0 or size % 32 for size in (args.input_width, args.input_height)):
        parser.error("--input_width and --input_height must be positive multiples of 32.")
    if args.max_samples < 0 or args.warmup < 0 or args.iterations < 1 or args.valid_iters < 1:
        parser.error("--max_samples/--warmup must be non-negative; iteration counts must be positive.")
    return args


def find_image_pairs(left_pattern, right_pattern, max_samples):
    """排序并配对左右图像，检查数量一致并按需截取样本。"""
    left_images = sorted(glob.glob(left_pattern, recursive=True))
    right_images = sorted(glob.glob(right_pattern, recursive=True))
    if not left_images or not right_images:
        raise FileNotFoundError(
            f"No stereo images found: left={left_pattern!r}, right={right_pattern!r}"
        )
    if len(left_images) != len(right_images):
        raise ValueError(f"Left/right image counts differ: {len(left_images)} vs {len(right_images)}")
    pairs = list(zip(left_images, right_images))
    return pairs[:max_samples] if max_samples else pairs


class ONNXBackend:
    """封装 CUDA ONNX Runtime 会话，并检查固定输入输出契约。"""

    def __init__(self, model_path, input_height, input_width):
        """创建会话并验证模型输入尺寸及视差输出名称。"""
        self.session = create_onnx_session(model_path)
        expected_shape = [1, 3, input_height, input_width]
        inputs = {info.name: info.shape for info in self.session.get_inputs()}
        for name in onnx_input_names(self.session):
            if inputs.get(name) != expected_shape:
                raise ValueError(
                    f"ONNX input {name!r} has shape {inputs.get(name)}; expected {expected_shape}."
                )
        if "disparity" not in {output.name for output in self.session.get_outputs()}:
            raise ValueError("ONNX model must have an output named 'disparity'.")

    def __call__(self, image1, image2):
        """调用 ONNX Runtime 执行左右图像的视差推理。"""
        return run_onnx(self.session, image1, image2)

    def close(self):
        """释放会话引用，使 ONNX Runtime 能回收其 GPU 资源。"""
        self.session = None


def create_backend(model_path, device, input_height, input_width):
    """根据扩展名选择 ONNX Runtime 或 TensorRT 后端。"""
    if model_path.suffix.lower() == ".onnx":
        return ONNXBackend(model_path, input_height, input_width)
    return TensorRTEngine(model_path, device)


def prepare_inputs(args):
    """将所有测试图像预处理到 CPU，供多个模型后端重复使用。"""
    pairs = find_image_pairs(args.left_imgs, args.right_imgs, args.max_samples)
    prepared = []
    for left_path, right_path in pairs:
        image1, image2, padder = load_pair(
            left_path,
            right_path,
            torch.device("cpu"),
            args.input_width,
            args.input_height,
            batch_size=1,
        )
        prepared.append((left_path, image1, image2, padder))
    return prepared


def infer(backend, image1, image2):
    """统一后端输出格式为 FP32 CPU 张量，方便后续比较和计时。"""
    output = backend(image1, image2)
    if isinstance(output, np.ndarray):
        output = torch.from_numpy(output)
    return output.float().cpu()


def run_backend_sample(backend, sample, device):
    """将缓存的单个左右目样本传到目标设备并执行推理。"""
    _, image1_cpu, image2_cpu, _ = sample
    image1 = image1_cpu.to(device)
    image2 = image2_cpu.to(device)
    return infer(backend, image1, image2)


def cleanup_backend(backend, device):
    """关闭后端、同步 CUDA 并清理 Python 与 PyTorch 缓存资源。"""
    try:
        if backend is not None:
            backend.close()
    finally:
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()


def run_speed(args, model_path, prepared, device):
    """预热并同步计时，返回平均延迟及由此计算的 FPS。"""
    backend = None
    try:
        backend = create_backend(model_path, device, args.input_height, args.input_width)
        for _ in range(args.warmup):
            run_backend_sample(backend, prepared[0], device)
        torch.cuda.synchronize(device)

        elapsed_ms = []
        for index in range(args.iterations):
            _, image1_cpu, image2_cpu, _ = prepared[index % len(prepared)]
            image1 = image1_cpu.to(device)
            image2 = image2_cpu.to(device)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            infer(backend, image1, image2)
            torch.cuda.synchronize(device)
            elapsed_ms.append((time.perf_counter() - start) * 1000)
            del image1, image2

        mean_ms = statistics.mean(elapsed_ms)
        return [(
            model_path.name, "Speed", "Overall", None, None, None,
            mean_ms, 1000.0 / mean_ms, "OK",
        )]
    finally:
        cleanup_backend(backend, device)


def compute_reference_outputs(args, prepared, device):
    """使用 FP32 PyTorch 模型计算每对图像的参考视差并及时释放模型资源。"""
    if not Path(args.restore_ckpt).is_file():
        raise FileNotFoundError(f"PyTorch reference checkpoint not found: {args.restore_ckpt}")
    model_args = SimpleNamespace(
        restore_ckpt=args.restore_ckpt,
        hidden_dims=args.hidden_dims,
        corr_levels=args.corr_levels,
        corr_radius=args.corr_radius,
        n_downsample=args.n_downsample,
        n_gru_layers=args.n_gru_layers,
        max_disp=args.max_disp,
        mixed_precision=False,
        precision_dtype="float32",
    )
    reference_model = None
    reference_outputs = []
    try:
        reference_model = load_model(model_args, device)
        with torch.inference_mode():
            for left_path, image1_cpu, image2_cpu, padder in prepared:
                image1 = image1_cpu.to(device)
                image2 = image2_cpu.to(device)
                reference = reference_model(
                    image1, image2, iters=args.valid_iters, test_mode=True
                ).float()
                reference = padder.unpad(reference)
                reference_outputs.append((left_path, reference.cpu().numpy().copy()))
                del image1, image2, reference
    finally:
        reference_model = None
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return reference_outputs


def run_accuracy(args, model_path, prepared, reference_outputs, device):
    """逐图比较后端与 PyTorch FP32 输出，并按像素数汇总总体误差。"""
    backend = None
    try:
        backend = create_backend(model_path, device, args.input_height, args.input_width)
        total_absolute_error = 0.0
        total_squared_error = 0.0
        total_pixels = 0
        maximum_error = 0.0
        rows = []

        with torch.inference_mode():
            for sample, (left_path, reference_array) in zip(prepared, reference_outputs):
                prediction = run_backend_sample(backend, sample, device)
                prediction = sample[3].unpad(prediction)
                prediction_array = prediction.numpy()
                max_error, mean_error, rmse = error_metrics(reference_array, prediction_array)
                errors = np.abs(reference_array - prediction_array)
                total_absolute_error += float(errors.sum())
                total_squared_error += float(np.square(errors, dtype=np.float64).sum())
                total_pixels += errors.size
                maximum_error = max(maximum_error, max_error)
                rows.append((
                    model_path.name, "Accuracy", Path(left_path).parent.name,
                    max_error, mean_error, rmse, None, None, "OK",
                ))

        # Overall 的 MAE/RMSE 按所有像素累计，避免不同尺寸样本被等权平均。
        rows.append((
            model_path.name, "Accuracy", "Overall", maximum_error,
            total_absolute_error / total_pixels,
            (total_squared_error / total_pixels) ** 0.5,
            None, None, "OK",
        ))
        return rows
    finally:
        cleanup_backend(backend, device)


def print_results_table(rows):
    """只显示本次有数据的列，并按列宽对齐评估结果。"""
    headers = (
        "Model", "Test", "Image pair", "Max abs", "Mean abs", "RMSE",
        "Latency ms", "FPS", "Status",
    )
    visible_columns = [
        index for index in range(len(headers))
        if any(row[index] not in (None, "") for row in rows)
    ]
    formatters = (
        str, str, str,
        lambda value: "-" if value is None else f"{value:.6f}",
        lambda value: "-" if value is None else f"{value:.6f}",
        lambda value: "-" if value is None else f"{value:.6f}",
        lambda value: "-" if value is None else f"{value:.2f}",
        lambda value: "-" if value is None else f"{value:.2f}",
        str,
    )
    formatted_rows = [
        tuple(formatters[index](row[index]) for index in visible_columns)
        for row in rows
    ]
    visible_headers = [headers[index] for index in visible_columns]
    widths = [
        max(len(header), *(len(row[column]) for row in formatted_rows))
        for column, header in enumerate(visible_headers)
    ]
    print(" | ".join(header.ljust(widths[index]) for index, header in enumerate(visible_headers)))
    print("-+-".join("-" * width for width in widths))
    for row in formatted_rows:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def error_row(model_path, test, message):
    """把单模型异常压缩为结果行，避免一个模型失败中断整批评估。"""
    message = message.splitlines()[0]
    if len(message) > 60:
        message = message[:57] + "..."
    return (
        model_path.name, test, "Overall", None, None, None, None, None,
        f"ERROR: {message}",
    )


def main():
    """执行速度和/或精度评估，并逐模型记录成功结果或错误信息。"""
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ONNX-GPU and TensorRT evaluation.")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must identify a CUDA device, for example cuda:0.")
    prepared = prepare_inputs(args)
    results = []
    reference_outputs = None
    reference_error = None

    if args.accuracy:
        try:
            reference_outputs = compute_reference_outputs(args, prepared, device)
        except Exception as error:
            reference_error = f"{type(error).__name__}: {error}"

    for model_path in args.model:
        if args.speed:
            try:
                results.extend(run_speed(args, model_path, prepared, device))
            except Exception as error:
                results.append(error_row(model_path, "Speed", f"{type(error).__name__}: {error}"))
        if args.accuracy:
            if reference_error is not None:
                results.append(error_row(model_path, "Accuracy", reference_error))
            else:
                try:
                    results.extend(
                        run_accuracy(args, model_path, prepared, reference_outputs, device)
                    )
                except Exception as error:
                    results.append(
                        error_row(model_path, "Accuracy", f"{type(error).__name__}: {error}")
                    )

    print_results_table(results)


if __name__ == "__main__":
    main()