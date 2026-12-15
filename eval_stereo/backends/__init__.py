"""Backend factory dispatching by model file extension."""

from __future__ import annotations

from pathlib import Path

from .base import StereoBackend
from .onnx_backend import OnnxRuntimeBackend
from .pytorch_backend import PyTorchBackend
from .trt_backend import TensorRTBackend


def infer_backend_type(model_path: str | Path) -> str:
    suffix = Path(model_path).suffix.lower()
    if suffix in (".pth", ".pt", ".ckpt"):
        return "pytorch"
    if suffix == ".onnx":
        return "onnx"
    if suffix in (".engine", ".trt", ".plan"):
        return "tensorrt"
    raise ValueError(
        f"Cannot infer backend from extension {suffix!r} for {model_path}. "
        "Supported extensions: .pth/.pt, .onnx, .engine/.trt"
    )


def create_backend(
    model_path: str | Path,
    model_family: str,
    *,
    device: str = "cuda:0",
    ort_provider: str = "cuda",
    allow_tf32: bool = False,
    iters: int = 32,
    mixed_precision: bool = False,
    repo_path: Path | None = None,
    max_disp: int = 192,
) -> StereoBackend:
    path = Path(model_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    btype = infer_backend_type(path)
    if btype == "onnx":
        device_id = 0
        if device.startswith("cuda:"):
            device_id = int(device.split(":", 1)[1])
        return OnnxRuntimeBackend(
            path,
            model_family,
            provider=ort_provider,
            device_id=device_id,
            allow_tf32=allow_tf32,
        )
    if btype == "tensorrt":
        return TensorRTBackend(path, model_family, device=device)
    if btype == "pytorch":
        return PyTorchBackend(
            path,
            model_family,
            device=device,
            iters=iters,
            mixed_precision=mixed_precision,
            allow_tf32=allow_tf32,
            repo_path=repo_path,
            max_disp=max_disp,
        )
    raise ValueError(f"Unhandled backend type: {btype}")


__all__ = [
    "OnnxRuntimeBackend",
    "PyTorchBackend",
    "StereoBackend",
    "TensorRTBackend",
    "create_backend",
    "infer_backend_type",
]
