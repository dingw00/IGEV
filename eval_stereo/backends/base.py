"""Abstract base class for stereo matching inference backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class StereoBackend(ABC):
    """Unified inference interface across PyTorch, ONNX Runtime, and TensorRT."""

    backend_type: str = "base"

    def __init__(self, model_path: Path, model_family: str) -> None:
        self.model_path = Path(model_path).resolve()
        self.model_family = model_family.lower()

    @property
    def fixed_hw(self) -> tuple[int, int] | None:
        """Return ``(height, width)`` if the model requires fixed input size, else ``None``."""
        return None

    def warmup(self, left: np.ndarray, right: np.ndarray, runs: int = 2) -> None:
        for _ in range(max(0, int(runs))):
            self.infer(left, right)

    @abstractmethod
    def infer(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Run stereo matching on preprocessed NCHW float32 arrays and return disparity."""

    def info(self) -> dict[str, Any]:
        return {
            "backend_type": self.backend_type,
            "model_family": self.model_family,
            "model_path": str(self.model_path),
            "fixed_hw": list(self.fixed_hw) if self.fixed_hw else None,
        }

    def close(self) -> None:
        """Release runtime resources if applicable."""

    def __enter__(self) -> "StereoBackend":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def match_stereo_input_names(names: list[str]) -> tuple[str, str]:
    """Resolve ``(left_name, right_name)`` from a model's declared input names."""
    if len(names) != 2:
        raise ValueError(f"Expected exactly 2 stereo inputs, got {len(names)}: {names}")

    name_set = set(names)
    known_pairs = (
        ("leftImage", "rightImage"),
        ("image1", "image2"),
        ("left", "right"),
        ("img_left", "img_right"),
        ("left_image", "right_image"),
        ("im0", "im1"),
    )
    for left_name, right_name in known_pairs:
        if name_set == {left_name, right_name}:
            return left_name, right_name

    # Fallback: preserve declared order
    return names[0], names[1]
