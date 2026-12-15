"""PyTorch inference backend supporting GGEV, IGEV, and FFLO checkpoints."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np

from .base import StereoBackend


@contextlib.contextmanager
def _isolated_core_import(repo_path: Path, package_prefix: str = "core") -> Iterator[None]:
    """Temporarily prepend ``repo_path`` to ``sys.path`` and isolate ``core.*`` modules
    so IGEV and FFLONet (which both define a top-level ``core`` package) do not collide."""
    repo_str = str(repo_path.resolve())
    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == package_prefix or name.startswith(f"{package_prefix}.")
    }
    for name in saved_modules:
        sys.modules.pop(name, None)

    sys.path.insert(0, repo_str)
    try:
        yield
    finally:
        if sys.path and sys.path[0] == repo_str:
            sys.path.pop(0)
        # Keep newly loaded modules out of global namespace before restoring
        for name in list(sys.modules.keys()):
            if name == package_prefix or name.startswith(f"{package_prefix}."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def _load_state_dict_flexible(model: Any, checkpoint_path: Path) -> None:
    import torch

    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint payload in {checkpoint_path}")

    candidates = [ckpt]
    if ckpt and all(str(k).startswith("module.") for k in ckpt.keys()):
        candidates.append({str(k)[7:]: v for k, v in ckpt.items()})

    last_err: Exception | None = None
    for state in candidates:
        try:
            model.load_state_dict(state, strict=True)
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed to load checkpoint {checkpoint_path}: {last_err}")


class PyTorchBackend(StereoBackend):
    """Loads and runs PyTorch ``.pth`` / ``.pt`` checkpoints for GGEV, IGEV, or FFLO."""

    backend_type = "pytorch"

    def __init__(
        self,
        model_path: Path,
        model_family: str,
        *,
        device: str = "cuda:0",
        iters: int = 32,
        mixed_precision: bool = False,
        allow_tf32: bool = False,
        repo_path: Path | None = None,
        max_disp: int = 192,
    ) -> None:
        super().__init__(model_path, model_family)
        import torch

        self.torch = torch
        self.device = torch.device(device if (torch.cuda.is_available() or device == "cpu") else "cpu")
        self.iters = int(iters)
        self.mixed_precision = bool(mixed_precision)
        self.allow_tf32 = bool(allow_tf32)
        self.max_disp = int(max_disp)

        if self.device.type == "cuda":
            torch.backends.cudnn.allow_tf32 = self.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = self.allow_tf32

        self.repo_path = self._resolve_repo_path(repo_path)
        self.model = self._build_and_load_model()

    def _resolve_repo_path(self, explicit: Path | None) -> Path:
        if explicit is not None:
            p = Path(explicit).resolve()
            if not p.is_dir():
                raise FileNotFoundError(f"Specified repo_path does not exist: {p}")
            return p

        project_root = Path(__file__).resolve().parents[2]
        if self.model_family == "igev":
            candidate = project_root / "IGEV-Stereo"
        elif self.model_family == "fflo":
            candidate = project_root.parent / "FFLONet"
        elif self.model_family == "ggev":
            candidate = project_root
            if not (candidate / "core_rt" / "ggev_stereo.py").is_file():
                raise FileNotFoundError(
                    "GGEV PyTorch source ('core_rt/ggev_stereo.py') not found in workspace. "
                    "Pass --ggev-repo pointing to the GGEV source directory, or evaluate GGEV .onnx / .engine files."
                )
        else:
            raise ValueError(f"Unsupported model_family={self.model_family!r}")

        if not candidate.is_dir():
            raise FileNotFoundError(
                f"Source repository for {self.model_family!r} not found at {candidate}. "
                f"Specify --{self.model_family}-repo explicitly."
            )
        return candidate

    def _build_and_load_model(self) -> Any:
        if self.model_family == "igev":
            model_args = SimpleNamespace(
                hidden_dims=[128, 128, 128],
                corr_levels=2,
                corr_radius=4,
                n_downsample=2,
                n_gru_layers=3,
                max_disp=self.max_disp,
                mixed_precision=self.mixed_precision,
                precision_dtype="float16" if self.mixed_precision else "float32",
            )
            with _isolated_core_import(self.repo_path, "core"):
                from core.igev_stereo import IGEVStereo  # type: ignore[import-not-found]

                model = IGEVStereo(model_args)
            _load_state_dict_flexible(model, self.model_path)
            model.to(self.device).eval()
            if hasattr(model, "freeze_bn"):
                model.freeze_bn()
            return model

        if self.model_family == "fflo":
            model_args = SimpleNamespace(
                max_disp=self.max_disp,
                mixed_precision=self.mixed_precision,
            )
            with _isolated_core_import(self.repo_path, "core"):
                from core.FFLONet import FFLONet  # type: ignore[import-not-found]

                model = FFLONet(model_args)
            _load_state_dict_flexible(model, self.model_path)
            model.to(self.device).eval()
            return model

        if self.model_family == "ggev":
            model_args = SimpleNamespace(
                encoder="vits",
                max_disp=self.max_disp,
                hidden_dim=96,
                corr_levels=2,
                corr_radius=4,
                n_downsample=2,
                n_gru_layers=1,
                mixed_precision=self.mixed_precision,
                precision_dtype="float16" if self.mixed_precision else "float32",
            )
            with _isolated_core_import(self.repo_path, "core_rt"):
                from core_rt.ggev_stereo import GGEVStereo  # type: ignore[import-not-found]

                model = GGEVStereo(model_args)
            _load_state_dict_flexible(model, self.model_path)
            model.to(self.device).eval()
            return model

        raise ValueError(f"Unsupported model_family={self.model_family!r}")

    def infer(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        torch = self.torch
        left_t = torch.from_numpy(np.ascontiguousarray(left)).to(self.device)
        right_t = torch.from_numpy(np.ascontiguousarray(right)).to(self.device)
        with torch.inference_mode():
            disp = self.model(left_t, right_t, iters=self.iters, test_mode=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if isinstance(disp, (tuple, list)):
            disp = disp[-1]
        return disp.detach().float().cpu().numpy()

    def info(self) -> dict[str, Any]:
        data = super().info()
        data.update(
            {
                "torch_version": self.torch.__version__,
                "device": str(self.device),
                "iters": self.iters,
                "mixed_precision": self.mixed_precision,
                "allow_tf32": self.allow_tf32,
                "repo_path": str(self.repo_path),
            }
        )
        return data

    def close(self) -> None:
        self.model = None
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()
