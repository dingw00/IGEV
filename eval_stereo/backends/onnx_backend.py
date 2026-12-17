"""ONNX Runtime inference backend for stereo matching models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import StereoBackend, match_stereo_input_names


class OnnxRuntimeBackend(StereoBackend):
    """Executes ``.onnx`` stereo models via ONNX Runtime (CUDA or CPU)."""

    backend_type = "onnx"

    def __init__(
        self,
        model_path: Path,
        model_family: str,
        *,
        provider: str = "cuda",
        device_id: int = 0,
        allow_tf32: bool = False,
    ) -> None:
        super().__init__(model_path, model_family)
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "ONNX backend requires onnxruntime / onnxruntime-gpu. "
                "Install it before running .onnx models."
            ) from exc

        self.ort = ort
        self.provider_mode = provider.lower()
        self.device_id = int(device_id)
        self.allow_tf32 = bool(allow_tf32)

        if self.provider_mode == "cuda" and hasattr(ort, "preload_dlls"):
            # On Windows, preloading nvidia-cudnn-cu13 before importing torch causes
            # WinError 127 when torch later loads its own cudnn_cnn64_9.dll.
            # Importing torch first lets both runtimes share cuDNN 9 cleanly while
            # preload_dlls loads the CUDA runtime/cuBLAS DLLs required by ORT.
            torch_loaded = False
            try:
                import torch  # noqa: F401

                torch_loaded = True
            except Exception:
                torch_loaded = False
            ort.preload_dlls(cuda=True, cudnn=not torch_loaded)

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if self.provider_mode == "cuda":
            available = ort.get_available_providers()
            if "CUDAExecutionProvider" not in available:
                raise RuntimeError(
                    "CUDAExecutionProvider is unavailable in current onnxruntime build "
                    f"(available: {available}). Install onnxruntime-gpu or pass --ort-provider cpu."
                )
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            cuda_opts: dict[str, Any] = {
                "device_id": str(self.device_id),
                "use_tf32": "1" if self.allow_tf32 else "0",
            }
            providers: list[Any] = [("CUDAExecutionProvider", cuda_opts)]
        elif self.provider_mode == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            raise ValueError(f"Unsupported ORT provider={provider!r}; use 'cuda' or 'cpu'.")

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=providers,
        )
        active = self.session.get_providers()
        if self.provider_mode == "cuda" and (not active or active[0] != "CUDAExecutionProvider"):
            raise RuntimeError(f"ONNX Runtime failed to activate CUDAExecutionProvider: {active}")

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        self.left_name, self.right_name = match_stereo_input_names([i.name for i in inputs])
        if len(outputs) < 1:
            raise RuntimeError(f"ONNX model has no outputs: {self.model_path}")
        self.output_name = outputs[0].name

        # Detect fixed spatial shape [B, C, H, W] if static integers are present
        in_shape = inputs[0].shape
        self._fixed_hw: tuple[int, int] | None = None
        if (
            len(in_shape) == 4
            and isinstance(in_shape[2], int)
            and isinstance(in_shape[3], int)
            and in_shape[2] > 0
            and in_shape[3] > 0
        ):
            self._fixed_hw = (int(in_shape[2]), int(in_shape[3]))

    @property
    def fixed_hw(self) -> tuple[int, int] | None:
        return self._fixed_hw

    def infer(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        outputs = self.session.run(
            [self.output_name],
            {
                self.left_name: np.ascontiguousarray(left),
                self.right_name: np.ascontiguousarray(right),
            },
        )
        return np.asarray(outputs[0], dtype=np.float32)

    def info(self) -> dict[str, Any]:
        data = super().info()
        data.update(
            {
                "ort_version": getattr(self.ort, "__version__", "unknown"),
                "active_providers": self.session.get_providers(),
                "allow_tf32": self.allow_tf32,
                "inputs": [self.left_name, self.right_name],
                "output": self.output_name,
            }
        )
        return data

    def close(self) -> None:
        self.session = None
