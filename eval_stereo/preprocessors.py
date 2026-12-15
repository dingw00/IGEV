"""Model-specific stereo image preprocessing and disparity postprocessing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from PIL import Image

ColorMode = Literal["RGB", "BGR"]
ScaleMode = Literal["raw_255", "zero_one", "minus_one_one", "imagenet"]
PadMode = Literal["sintel", "kitti"]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass(frozen=True)
class PreprocessSpec:
    """Declarative preprocessing contract for a stereo matching model."""

    model_family: str
    color_mode: ColorMode = "RGB"
    scale_mode: ScaleMode = "raw_255"
    divis_by: int = 32
    pad_mode: PadMode = "sintel"
    target_height: int | None = None
    target_width: int | None = None
    dtype: str = "float32"


@dataclass(frozen=True)
class TransformMeta:
    """Geometry transform metadata needed to invert padding and resizing."""

    orig_height: int
    orig_width: int
    resized_height: int
    resized_width: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int

    @property
    def width_scale(self) -> float:
        return self.orig_width / float(self.resized_width)

    @property
    def was_resized(self) -> bool:
        return (self.orig_height != self.resized_height) or (
            self.orig_width != self.resized_width
        )


# Verified contracts from repository source code:
# - GGEV: RGB float32 [0, 255] NCHW; normalizes internally with ImageNet mean/std.
# - IGEV: RGB float32 [0, 255] NCHW; normalizes internally via 2*(x/255)-1.
# - FFLO: RGB float32 [0, 255] NCHW; normalizes internally via 2*(x/255)-1.
DEFAULT_SPECS: dict[str, PreprocessSpec] = {
    "ggev": PreprocessSpec(
        model_family="ggev",
        color_mode="RGB",
        scale_mode="raw_255",
        divis_by=32,
        pad_mode="sintel",
    ),
    "igev": PreprocessSpec(
        model_family="igev",
        color_mode="RGB",
        scale_mode="raw_255",
        divis_by=32,
        pad_mode="sintel",
    ),
    "fflo": PreprocessSpec(
        model_family="fflo",
        color_mode="RGB",
        scale_mode="raw_255",
        divis_by=32,
        pad_mode="sintel",
    ),
}


def get_default_spec(
    model_family: str,
    *,
    color_mode: ColorMode | None = None,
    scale_mode: ScaleMode | None = None,
    target_height: int | None = None,
    target_width: int | None = None,
) -> PreprocessSpec:
    family = model_family.lower()
    if family not in DEFAULT_SPECS:
        raise ValueError(
            f"Unsupported model_family={model_family!r}. "
            f"Choose from: {sorted(DEFAULT_SPECS)}"
        )
    spec = DEFAULT_SPECS[family]
    if color_mode is not None:
        spec = replace(spec, color_mode=color_mode)
    if scale_mode is not None:
        spec = replace(spec, scale_mode=scale_mode)
    if target_height is not None:
        spec = replace(spec, target_height=int(target_height))
    if target_width is not None:
        spec = replace(spec, target_width=int(target_width))
    return spec


class StereoPreprocessor:
    """Applies model-specific preprocessing and restores disparity to original pixels."""

    def __init__(self, spec: PreprocessSpec) -> None:
        self.spec = spec

    def _prepare_single(self, rgb_u8: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        img = rgb_u8
        if img.shape[0] != target_h or img.shape[1] != target_w:
            pil = Image.fromarray(img).resize((target_w, target_h), Image.Resampling.BILINEAR)
            img = np.asarray(pil, dtype=np.uint8)

        if self.spec.color_mode == "BGR":
            img = img[:, :, ::-1]

        arr = img.transpose(2, 0, 1).astype(np.float32, copy=False)  # [3, H, W]

        if self.spec.scale_mode == "raw_255":
            pass
        elif self.spec.scale_mode == "zero_one":
            arr = arr / 255.0
        elif self.spec.scale_mode == "minus_one_one":
            arr = 2.0 * (arr / 255.0) - 1.0
        elif self.spec.scale_mode == "imagenet":
            arr = ((arr / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
        else:
            raise ValueError(f"Unsupported scale_mode: {self.spec.scale_mode!r}")

        return arr

    def _compute_padding(self, h: int, w: int) -> tuple[int, int, int, int]:
        div = self.spec.divis_by
        if div <= 1:
            return 0, 0, 0, 0
        pad_ht = ((h // div + 1) * div - h) % div
        pad_wd = ((w // div + 1) * div - w) % div
        if self.spec.pad_mode == "kitti":
            return pad_ht, 0, 0, pad_wd
        # sintel mode (matches InputPadder in IGEV / FFLONet)
        return pad_ht // 2, pad_ht - pad_ht // 2, pad_wd // 2, pad_wd - pad_wd // 2

    def preprocess(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        fixed_hw: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, TransformMeta]:
        """Convert uint8 RGB [H, W, 3] stereo pair to NCHW float32 tensors."""
        orig_h, orig_w = left_rgb.shape[:2]

        # Fixed backend shape takes precedence when user did not explicitly override
        target_h = self.spec.target_height or (fixed_hw[0] if fixed_hw else orig_h)
        target_w = self.spec.target_width or (fixed_hw[1] if fixed_hw else orig_w)

        left = self._prepare_single(left_rgb, target_h, target_w)
        right = self._prepare_single(right_rgb, target_h, target_w)

        pad_top, pad_bottom, pad_left, pad_right = self._compute_padding(target_h, target_w)
        if any((pad_top, pad_bottom, pad_left, pad_right)):
            pad_width = ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right))
            left = np.pad(left, pad_width, mode="edge")
            right = np.pad(right, pad_width, mode="edge")

        out_dtype = np.float16 if self.spec.dtype == "float16" else np.float32
        left_batch = np.ascontiguousarray(left[None, ...], dtype=out_dtype)
        right_batch = np.ascontiguousarray(right[None, ...], dtype=out_dtype)

        meta = TransformMeta(
            orig_height=orig_h,
            orig_width=orig_w,
            resized_height=target_h,
            resized_width=target_w,
            pad_top=pad_top,
            pad_bottom=pad_bottom,
            pad_left=pad_left,
            pad_right=pad_right,
        )
        return left_batch, right_batch, meta

    def postprocess(self, disp: np.ndarray, meta: TransformMeta) -> np.ndarray:
        """Unpad and rescale predicted disparity back to original float32 [H, W]."""
        arr = np.asarray(disp, dtype=np.float32)
        arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D disparity after squeeze, got shape {arr.shape}")

        h_pad, w_pad = arr.shape
        y0 = meta.pad_top
        y1 = h_pad - meta.pad_bottom if meta.pad_bottom > 0 else h_pad
        x0 = meta.pad_left
        x1 = w_pad - meta.pad_right if meta.pad_right > 0 else w_pad
        arr = arr[y0:y1, x0:x1]

        if meta.was_resized:
            pil = Image.fromarray(arr, mode="F").resize(
                (meta.orig_width, meta.orig_height), Image.Resampling.BILINEAR
            )
            # Horizontal scaling changes disparity scale proportionally to width ratio.
            arr = np.asarray(pil, dtype=np.float32) * float(meta.width_scale)

        return np.ascontiguousarray(arr, dtype=np.float32)
