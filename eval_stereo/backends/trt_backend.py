"""TensorRT inference backend for stereo matching engines (.engine / .trt)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import StereoBackend, match_stereo_input_names


def _read_engine_trt_version_hint(engine_path: Path) -> str | None:
    """Best-effort extraction of serialized TRT version bytes from plan header."""
    try:
        head = engine_path.read_bytes()[:64]
        if head.startswith(b"ftrt") and len(head) >= 28:
            major, minor, patch, build = head[24], head[25], head[26], head[27]
            return f"{major}.{minor}.{patch}.{build}"
    except OSError:
        pass
    return None


class TensorRTBackend(StereoBackend):
    """Executes serialized TensorRT ``.engine`` files using PyTorch CUDA buffers."""

    backend_type = "tensorrt"

    def __init__(
        self,
        model_path: Path,
        model_family: str,
        *,
        device: str = "cuda:0",
    ) -> None:
        super().__init__(model_path, model_family)
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT backend requires the 'tensorrt' Python package."
            ) from exc

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT backend uses PyTorch CUDA tensors for device memory buffers."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT backend requires a CUDA-capable GPU.")

        self.trt = trt
        self.torch = torch
        self.device = torch.device(device)

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        plan_bytes = self.model_path.read_bytes()
        self.engine = self.runtime.deserialize_cuda_engine(plan_bytes)
        if self.engine is None:
            hint = _read_engine_trt_version_hint(self.model_path)
            raise RuntimeError(
                f"Failed to deserialize TensorRT engine: {self.model_path}. "
                f"Installed TensorRT={trt.__version__}, engine header version hint={hint}. "
                "TensorRT engines must match the major/minor TensorRT version used to build them."
            )

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(
                f"Failed to create TensorRT execution context for {self.model_path}. "
                "Check available GPU memory."
            )

        self.stream = torch.cuda.Stream(device=self.device)
        self.legacy = not hasattr(self.engine, "num_io_tensors")

        if self.legacy:
            input_names = [
                self.engine.get_binding_name(i)
                for i in range(self.engine.num_bindings)
                if self.engine.binding_is_input(i)
            ]
            output_names = [
                self.engine.get_binding_name(i)
                for i in range(self.engine.num_bindings)
                if not self.engine.binding_is_input(i)
            ]
        else:
            input_names = []
            output_names = []
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    input_names.append(name)
                else:
                    output_names.append(name)

        self.left_name, self.right_name = match_stereo_input_names(input_names)
        if len(output_names) < 1:
            raise RuntimeError(f"TensorRT engine has no outputs: {self.model_path}")
        self.output_name = output_names[0]

        # Inspect static spatial shape
        if self.legacy:
            idx = self.engine.get_binding_index(self.left_name)
            in_shape = tuple(self.engine.get_binding_shape(idx))
        else:
            in_shape = tuple(self.engine.get_tensor_shape(self.left_name))

        self._fixed_hw: tuple[int, int] | None = None
        if len(in_shape) == 4 and in_shape[2] > 0 and in_shape[3] > 0:
            self._fixed_hw = (int(in_shape[2]), int(in_shape[3]))

    @property
    def fixed_hw(self) -> tuple[int, int] | None:
        return self._fixed_hw

    def _trt_dtype_to_torch(self, trt_dtype: Any) -> Any:
        trt = self.trt
        torch = self.torch
        mapping = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT8: torch.int8,
            trt.DataType.BOOL: torch.bool,
        }
        if hasattr(trt.DataType, "BF16"):
            mapping[trt.DataType.BF16] = torch.bfloat16
        return mapping.get(trt_dtype, torch.float32)

    def infer(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        torch = self.torch
        left_t = torch.from_numpy(np.ascontiguousarray(left)).to(self.device)
        right_t = torch.from_numpy(np.ascontiguousarray(right)).to(self.device)
        inputs = {self.left_name: left_t, self.right_name: right_t}

        caller_stream = torch.cuda.current_stream(self.device)
        stream = self.stream
        stream.wait_stream(caller_stream)

        if self.legacy:
            bindings = [0] * self.engine.num_bindings
            for name, tensor in inputs.items():
                idx = self.engine.get_binding_index(name)
                expected = tuple(self.engine.get_binding_shape(idx))
                if expected != tuple(tensor.shape):
                    raise ValueError(
                        f"TensorRT input {name!r} shape mismatch: got {tuple(tensor.shape)}, expected {expected}"
                    )
                target_dtype = self._trt_dtype_to_torch(self.engine.get_binding_dtype(idx))
                if tensor.dtype != target_dtype:
                    tensor = tensor.to(target_dtype).contiguous()
                    inputs[name] = tensor
                bindings[idx] = tensor.data_ptr()

            out_idx = self.engine.get_binding_index(self.output_name)
            out_shape = tuple(self.context.get_binding_shape(out_idx))
            out_dtype = self._trt_dtype_to_torch(self.engine.get_binding_dtype(out_idx))
            output_t = torch.empty(out_shape, device=self.device, dtype=out_dtype)
            bindings[out_idx] = output_t.data_ptr()

            if not self.context.execute_async_v2(bindings, stream.cuda_stream):
                raise RuntimeError("TensorRT execute_async_v2 failed.")
        else:
            for name, tensor in inputs.items():
                expected = tuple(self.engine.get_tensor_shape(name))
                if any(d < 0 for d in expected):
                    self.context.set_input_shape(name, tuple(tensor.shape))
                elif expected != tuple(tensor.shape):
                    raise ValueError(
                        f"TensorRT input {name!r} shape mismatch: got {tuple(tensor.shape)}, expected {expected}"
                    )
                target_dtype = self._trt_dtype_to_torch(self.engine.get_tensor_dtype(name))
                if tensor.dtype != target_dtype:
                    tensor = tensor.to(target_dtype).contiguous()
                    inputs[name] = tensor
                self.context.set_tensor_address(name, tensor.data_ptr())

            out_shape = tuple(self.context.get_tensor_shape(self.output_name))
            out_dtype = self._trt_dtype_to_torch(self.engine.get_tensor_dtype(self.output_name))
            output_t = torch.empty(out_shape, device=self.device, dtype=out_dtype)
            self.context.set_tensor_address(self.output_name, output_t.data_ptr())

            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT execute_async_v3 failed.")

        stream.synchronize()
        return output_t.float().cpu().numpy()

    def info(self) -> dict[str, Any]:
        data = super().info()
        data.update(
            {
                "tensorrt_version": getattr(self.trt, "__version__", "unknown"),
                "device": str(self.device),
                "inputs": [self.left_name, self.right_name],
                "output": self.output_name,
            }
        )
        return data

    def close(self) -> None:
        if getattr(self, "stream", None) is not None:
            try:
                self.stream.synchronize()
            finally:
                self.context = None
                self.engine = None
                self.runtime = None
                self.stream = None
