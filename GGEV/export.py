#!/usr/bin/env python3
"""Export GGEV stereo matching model to a fixed-shape ONNX model.

Target example:
    input : left, right -> float32 [1, 3, 1024, 1280], RGB, value range 0..255
    output: disparity   -> float32 [1, 1, 1024, 1280]
    recurrent iterations are fixed in the graph (default: 32)

This file lives in ``GGEV_ONNX_CPP`` and resolves the repository root itself,
so it can be launched from any working directory.
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import inspect
import os
import sys
import types
from pathlib import Path
from typing import Iterator

# Disable xFormers before importing Depth Anything / DINOv2.
# Standard attention is exportable; xFormers memory_efficient_attention usually is not.
os.environ.setdefault("XFORMERS_DISABLED", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "core_rt"))


def _unpatched_natten(*_: object, **__: object) -> torch.Tensor:
    raise RuntimeError("NATTEN placeholder was called before the ONNX patch was installed")


# A clean GGEV checkout imports ``natten.functional.na2d_av`` eagerly. Newer
# NATTEN versions removed that symbol, while export does not need the native op
# at all. Install a temporary import-compatible placeholder; it is replaced by
# ``na2d_av_onnx`` before constructing or running the model.
try:
    import natten.functional as _natten_functional
    if not hasattr(_natten_functional, "na2d_av"):
        _natten_functional.na2d_av = _unpatched_natten
except ImportError:
    _natten_package = types.ModuleType("natten")
    _natten_functional = types.ModuleType("natten.functional")
    _natten_functional.na2d_av = _unpatched_natten
    _natten_package.functional = _natten_functional
    sys.modules["natten"] = _natten_package
    sys.modules["natten.functional"] = _natten_functional

import core_rt.dynamicconv as dynamicconv_mod
import core_rt.ggev_stereo as ggev_mod
from core_rt.ggev_stereo import GGEVStereo
from core_rt.utils.utils import bilinear_sampler


# -----------------------------------------------------------------------------
# ONNX-friendly replacements
# -----------------------------------------------------------------------------

def na2d_av_onnx(
    attn: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int,
    dilation: int = 1,
    **_: object,
) -> torch.Tensor:
    """Pure-PyTorch replacement for natten.functional.na2d_av.

    Shapes:
        attn : [B, G, H, W, K*K]
        value: [B, G, H, W, C]
        out  : [B, G, H, W, C]

    This implements NATTEN's shifted full neighborhood at image boundaries.
    It is much slower than the CUDA NATTEN kernel, but it can be represented by
    standard ONNX Gather/Mul/Add operators. GGEV uses dilation=1 here.
    """
    if dilation != 1:
        raise ValueError("This GGEV ONNX fallback currently supports dilation=1 only.")
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd.")

    b, g, h, w, c = value.shape
    k = int(kernel_size)
    k2 = k * k
    radius = k // 2

    # NATTEN keeps a full KxK neighborhood by shifting the window inward at
    # image boundaries. For fixed-shape export, H and W become graph constants.
    rows = torch.arange(h, device=value.device, dtype=torch.long)
    cols = torch.arange(w, device=value.device, dtype=torch.long)
    start_h = torch.clamp(rows - radius, min=0, max=h - k)
    start_w = torch.clamp(cols - radius, min=0, max=w - k)

    value_flat = value.reshape(b, g, h * w, c)
    out = torch.zeros_like(value)

    offset = 0
    for dy in range(k):
        selected_h = start_h + dy
        for dx in range(k):
            selected_w = start_w + dx
            spatial_index = (
                selected_h[:, None] * w + selected_w[None, :]
            ).reshape(-1)
            neighbor = value_flat.index_select(2, spatial_index).reshape(b, g, h, w, c)
            out = out + attn[..., offset : offset + 1] * neighbor
            offset += 1

    if offset != k2:
        raise RuntimeError("Internal neighborhood indexing error.")
    return out


def _shifted_window_axis(
    value: torch.Tensor,
    axis: int,
    kernel_size: int,
    offset: int,
) -> torch.Tensor:
    """Select NATTEN's shifted-window indices using Slice/Expand/Concat.

    For an odd K, border queries share the first/last complete K-wide window.
    The mapping is piecewise constant/linear, so fixed-shape export can express
    it without the expensive flattened Gather used by ``index_select``.
    """
    radius = kernel_size // 2
    size = int(value.shape[axis])
    middle_length = size - kernel_size + 1

    first = value.narrow(axis, offset, 1)
    last = value.narrow(axis, size - kernel_size + offset, 1)
    expanded_shape = list(value.shape)
    expanded_shape[axis] = radius
    first = first.expand(*expanded_shape)
    last = last.expand(*expanded_shape)
    middle = value.narrow(axis, offset, middle_length)
    return torch.cat((first, middle, last), dim=axis)


def na2d_av_onnx_slice(
    attn: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int,
    dilation: int = 1,
    **_: object,
) -> torch.Tensor:
    """Exact fixed-shape NATTEN fallback without ONNX Gather operators."""
    if dilation != 1:
        raise ValueError("This GGEV ONNX fallback currently supports dilation=1 only.")
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd.")

    out = torch.zeros_like(value)
    offset = 0
    for dy in range(int(kernel_size)):
        rows = _shifted_window_axis(value, 2, int(kernel_size), dy)
        for dx in range(int(kernel_size)):
            neighbor = _shifted_window_axis(rows, 3, int(kernel_size), dx)
            out = out + attn[..., offset : offset + 1] * neighbor
            offset += 1
    return out


def groupwise_correlation_onnx(
    fea1: torch.Tensor,
    fea2: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    b, c, h, w = fea1.shape
    if c % num_groups != 0:
        raise ValueError(f"channels={c} is not divisible by groups={num_groups}")
    channels_per_group = c // num_groups
    return (fea1 * fea2).reshape(
        b, num_groups, channels_per_group, h, w
    ).mean(dim=2)


def build_gwc_volume_onnx(
    refimg_fea: torch.Tensor,
    targetimg_fea: torch.Tensor,
    maxdisp: int,
    num_groups: int,
) -> torch.Tensor:
    """Avoid in-place slice assignment used by the original implementation."""
    planes: list[torch.Tensor] = []
    for disparity in range(int(maxdisp)):
        if disparity == 0:
            corr = groupwise_correlation_onnx(
                refimg_fea, targetimg_fea, num_groups
            )
        else:
            corr_valid = groupwise_correlation_onnx(
                refimg_fea[..., disparity:],
                targetimg_fea[..., :-disparity],
                num_groups,
            )
            corr = F.pad(corr_valid, (disparity, 0, 0, 0))
        planes.append(corr.unsqueeze(2))
    return torch.cat(planes, dim=2).contiguous()


class CombinedGeoEncodingVolumeONNX:
    """Device-safe replacement for Combined_Geo_Encoding_Volume."""

    def __init__(
        self,
        geo_volume: torch.Tensor,
        num_levels: int = 2,
        radius: int = 4,
    ) -> None:
        self.num_levels = int(num_levels)
        self.radius = int(radius)
        self.geo_volume_pyramid: list[torch.Tensor] = []

        b, c, d, h, w = geo_volume.shape
        volume = geo_volume.permute(0, 3, 4, 1, 2).reshape(b * h * w, c, 1, d)
        self.geo_volume_pyramid.append(volume)

        dx = torch.linspace(
            -self.radius,
            self.radius,
            2 * self.radius + 1,
            device=geo_volume.device,
            dtype=geo_volume.dtype,
        )
        self.dx = dx.reshape(1, 1, 2 * self.radius + 1, 1)

        for _ in range(self.num_levels - 1):
            volume = F.avg_pool2d(volume, kernel_size=(1, 2), stride=(1, 2))
            self.geo_volume_pyramid.append(volume)

    def __call__(self, disp: torch.Tensor) -> torch.Tensor:
        b, _, h, w = disp.shape
        outputs: list[torch.Tensor] = []

        for level, volume in enumerate(self.geo_volume_pyramid):
            x0 = self.dx + disp.reshape(b * h * w, 1, 1, 1) / (2**level)
            y0 = torch.zeros_like(x0)
            coords = torch.cat((x0, y0), dim=-1)
            sampled = bilinear_sampler(volume, coords)
            sampled = sampled.reshape(b, h, w, -1)
            outputs.append(sampled)

        return torch.cat(outputs, dim=-1).permute(0, 3, 1, 2).contiguous().float()


def normalize_image_onnx(image: torch.Tensor) -> torch.Tensor:
    mean = image.new_tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = image.new_tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    return ((image / 255.0) - mean) / std


class AdaptiveAvgPool2dONNX(nn.Module):
    """Exportable replacement for nn.AdaptiveAvgPool2d.

    torch.onnx can only express adaptive average pooling when the output size
    divides the input size (it falls back to a single AveragePool). GGEV's
    DynamicConvBlock uses nn.AdaptiveAvgPool2d(7) on feature maps whose H/W
    (e.g. 256x320) are not multiples of 7, which cannot be traced. Here we
    compute the exact adaptive-average-pool output with plain Slice/ReduceMean
    ops; the fixed spatial shapes make every bin edge a Python int, so the
    for-loops below are statically unrolled during tracing.
    """

    def __init__(self, output_size) -> None:
        super().__init__()
        if isinstance(output_size, int):
            self.oh = output_size
            self.ow = output_size
        else:
            self.oh, self.ow = int(output_size[0]), int(output_size[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        oh, ow = self.oh, self.ow
        rows: list[list[int]] = [
            [(i * h) // oh, ((i + 1) * h + oh - 1) // oh] for i in range(oh)
        ]
        cols: list[list[int]] = [
            [(j * w) // ow, ((j + 1) * w + ow - 1) // ow] for j in range(ow)
        ]
        pool = []
        for sh, eh in rows:
            row_bins = []
            for sw, ew in cols:
                row_bins.append(x[:, :, sh:eh, sw:ew].mean(dim=(2, 3)))
            pool.append(torch.stack(row_bins, dim=-1))
        return torch.stack(pool, dim=-2)


def replace_adaptive_pool(module: nn.Module) -> None:
    """Replace every nn.AdaptiveAvgPool2d with the exportable variant."""

    def _target(orig: nn.Module) -> nn.Module:
        o = orig.output_size
        o = (o, o) if isinstance(orig.output_size, int) else tuple(orig.output_size)
        # Only the non-1x1 case is problematic; keep 1x1 (GlobalAveragePool) as
        # AdaptiveAvgPool2d is still valid there. We replace all uniformly for
        # a single code path and identical numerics.
        return AdaptiveAvgPool2dONNX(o)  # type: ignore[arg-type]

    for name, child in module.named_children():
        if isinstance(child, nn.AdaptiveAvgPool2d):
            setattr(module, name, _target(child))
        else:
            replace_adaptive_pool(child)


class PlainAddONNX(nn.Module):
    """Replacement for quantized.FloatFunctional used as a plain residual add."""

    def add(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return left + right


class PhaseConvPixelShuffle2d(nn.Module):
    """Exact ConvTranspose2d(k=4,s=2,p=1) using Conv2d + PixelShuffle.

    Each output sub-pixel phase has a dense 2x2 kernel and asymmetric one-pixel
    input padding. This avoids both zero-filled sparse kernels and the slow
    cuDNN ConvTranspose path observed on the target GTX 1650.
    """

    def __init__(self, source: nn.ConvTranspose2d) -> None:
        super().__init__()
        if not (
            source.kernel_size == (4, 4)
            and source.stride == (2, 2)
            and source.padding == (1, 1)
            and source.output_padding == (0, 0)
            and source.dilation == (1, 1)
            and source.groups == 1
        ):
            raise ValueError("Unsupported ConvTranspose2d configuration")

        self.out_channels = source.out_channels
        self.register_buffer(
            "bias",
            source.bias.detach().clone() if source.bias is not None else None,
        )

        # ConvTranspose weights are [Cin, Cout, Kh, Kw], while Conv2d uses
        # [Cout, Cin, Kh, Kw]. Build one compact 2x2 kernel per output phase.
        original = source.weight.detach()
        for rh in range(2):
            for rw in range(2):
                phase = original.new_zeros(source.out_channels, source.in_channels, 2, 2)
                start_h = -1 if rh == 0 else 0
                start_w = -1 if rw == 0 else 0
                for qh in range(2):
                    delta_h = start_h + qh
                    ah = rh + 1 - 2 * delta_h
                    for qw in range(2):
                        delta_w = start_w + qw
                        aw = rw + 1 - 2 * delta_w
                        phase[:, :, qh, qw] = original[:, :, ah, aw].transpose(0, 1)
                self.register_buffer(f"weight_{rh}_{rw}", phase)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        for rh in range(2):
            for rw in range(2):
                pad_left = 1 if rw == 0 else 0
                pad_right = 1 - pad_left
                pad_top = 1 if rh == 0 else 0
                pad_bottom = 1 - pad_top
                padded = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))
                weight = getattr(self, f"weight_{rh}_{rw}")
                outputs.append(F.conv2d(padded, weight, self.bias))

        b, _, h, w = outputs[0].shape
        phases = torch.stack(outputs, dim=2).reshape(
            b, self.out_channels * 4, h, w
        )
        return F.pixel_shuffle(phases, 2)


def replace_deconv2d(module: nn.Module, implementation: str) -> int:
    """Replace supported 2D transposed convolutions recursively."""
    if implementation == "native":
        return 0
    if implementation != "phase_conv":
        raise ValueError(f"Unknown ConvTranspose2d implementation: {implementation}")

    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.ConvTranspose2d) and (
            child.kernel_size == (4, 4)
            and child.stride == (2, 2)
            and child.padding == (1, 1)
            and child.output_padding == (0, 0)
            and child.dilation == (1, 1)
            and child.groups == 1
        ):
            setattr(module, name, PhaseConvPixelShuffle2d(child))
            replaced += 1
        else:
            replaced += replace_deconv2d(child, implementation)
    return replaced


def replace_float_functional(module: nn.Module) -> None:
    """Remove quantization helper modules which are unnecessary for FP32 export."""
    ao_nn = getattr(getattr(torch, "ao", None), "nn", None)
    candidates = (
        getattr(getattr(nn, "quantized", None), "FloatFunctional", None),
        getattr(getattr(ao_nn, "quantized", None), "FloatFunctional", None),
    )
    float_functional_types = tuple(
        dict.fromkeys(cls for cls in candidates if isinstance(cls, type))
    )

    for name, child in module.named_children():
        if float_functional_types and isinstance(child, float_functional_types):
            setattr(module, name, PlainAddONNX())
        else:
            replace_float_functional(child)



@contextlib.contextmanager
def disable_implicit_gemm_import() -> Iterator[None]:
    """Force DynamicConvBlock to instantiate ordinary nn.Conv2d layers."""
    real_import = builtins.__import__
    saved_module = sys.modules.pop("depthwise_conv2d_implicit_gemm", None)

    def guarded_import(name: str, *args: object, **kwargs: object):
        if name == "depthwise_conv2d_implicit_gemm":
            raise ImportError("Disabled during ONNX export")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = guarded_import
    try:
        yield
    finally:
        builtins.__import__ = real_import
        if saved_module is not None:
            sys.modules["depthwise_conv2d_implicit_gemm"] = saved_module


def check_natten_replacement(original_na2d_av) -> None:
    """Numerically compare the fallback with NATTEN on small tensors."""
    if not torch.cuda.is_available():
        print("[WARN] CUDA unavailable; skipping NATTEN equivalence test.")
        return

    torch.manual_seed(7)
    for k in (5, 7):
        b, g, h, w, c = 1, 4, 11, 13, 2
        logits = torch.randn(b, g, h, w, k * k, device="cuda")
        attn = torch.softmax(logits, dim=-1).contiguous()
        value = torch.randn(b, g, h, w, c, device="cuda").contiguous()

        with torch.no_grad():
            reference = original_na2d_av(attn, value, kernel_size=k)
            fallback = na2d_av_onnx(attn, value, kernel_size=k)

        max_abs = (reference - fallback).abs().max().item()
        mean_abs = (reference - fallback).abs().mean().item()
        print(
            f"[CHECK] NATTEN fallback K={k}: "
            f"max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}"
        )
        if max_abs > 1e-4:
            raise RuntimeError(
                "The ONNX NATTEN replacement does not match the installed "
                f"NATTEN implementation for K={k}. Do not export this graph."
            )


def install_export_patches(check_natten: bool, natten_impl: str = "gather") -> None:
    original_na2d_av = dynamicconv_mod.na2d_av

    if check_natten:
        if original_na2d_av is None:
            raise RuntimeError(
                "Original NATTEN na2d_av is unavailable. "
                "Run with --skip_natten_check."
            )
        check_natten_replacement(original_na2d_av)

    if natten_impl == "gather":
        dynamicconv_mod.na2d_av = na2d_av_onnx
    elif natten_impl == "slice":
        dynamicconv_mod.na2d_av = na2d_av_onnx_slice
    else:
        raise ValueError(f"Unknown NATTEN export implementation: {natten_impl}")
    ggev_mod.build_gwc_volume = build_gwc_volume_onnx
    ggev_mod.Combined_Geo_Encoding_Volume = CombinedGeoEncodingVolumeONNX
    ggev_mod.normalize_image = normalize_image_onnx


def load_checkpoint_flexible(model: nn.Module, checkpoint_path: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a state_dict-like mapping.")

    candidates = [checkpoint]
    if checkpoint and all(str(k).startswith("module.") for k in checkpoint.keys()):
        candidates.append({str(k)[7:]: v for k, v in checkpoint.items()})

    last_error: Exception | None = None
    for state in candidates:
        try:
            model.load_state_dict(state, strict=True)
            return
        except Exception as exc:  # noqa: BLE001 - show final load error
            last_error = exc

    raise RuntimeError(f"Failed to load checkpoint strictly: {last_error}")


class FixedGGEVONNX(nn.Module):
    def __init__(self, model: nn.Module, iters: int) -> None:
        super().__init__()
        self.model = model
        self.iters = int(iters)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # test_mode=True returns only the final full-resolution disparity.
        return self.model(left, right, iters=self.iters, test_mode=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--restore_ckpt",
        default=str(REPO_ROOT / "pretrained_models" / "ggev" / "sceneflow.pth"),
    )
    parser.add_argument(
        "--output",
        default=str(THIS_DIR / "models" / "GGEV_it32_1280_1024.onnx"),
    )
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--iters", type=int, default=32)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--encoder", default="vits")
    parser.add_argument("--max_disp", type=int, default=192)
    parser.add_argument("--hidden_dim", type=int, default=96)
    parser.add_argument("--corr_levels", type=int, default=2)
    parser.add_argument("--corr_radius", type=int, default=4)
    parser.add_argument("--n_downsample", type=int, default=2)
    parser.add_argument("--n_gru_layers", type=int, default=1)
    parser.add_argument("--skip_natten_check", action="store_true")
    parser.add_argument(
        "--natten_impl",
        choices=("gather", "slice"),
        default="gather",
        help="standard-ONNX implementation used for NATTEN neighborhood attention",
    )
    parser.add_argument(
        "--deconv2d_impl",
        choices=("native", "phase_conv"),
        default="native",
        help="implementation for k4/s2/p1 ConvTranspose2d layers",
    )
    parser.add_argument("--check_onnx", action="store_true")

    # Attributes accessed by the original model.
    parser.set_defaults(mixed_precision=False, precision_dtype="float32")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.height % 32 != 0 or args.width % 32 != 0:
        raise ValueError(
            "For this fixed export, height and width must be divisible by 32. "
            "1024x1280 already satisfies this requirement."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("GGEV ONNX export requires a CUDA GPU in this setup.")

    install_export_patches(
        check_natten=not args.skip_natten_check,
        natten_impl=args.natten_impl,
    )

    # If the optional custom implicit-GEMM package is installed, force the
    # model to build standard depthwise Conv2d modules for ONNX compatibility.
    with disable_implicit_gemm_import():
        model = GGEVStereo(args)

    load_checkpoint_flexible(model, args.restore_ckpt)
    replace_adaptive_pool(model)
    replace_float_functional(model)
    replaced_deconvs = replace_deconv2d(model, args.deconv2d_impl)
    if replaced_deconvs:
        print(f"[INFO] Replaced ConvTranspose2d modules: {replaced_deconvs}")
    model = model.cuda().eval()
    export_model = FixedGGEVONNX(model, args.iters).cuda().eval()

    left = torch.rand(1, 3, args.height, args.width, device="cuda") * 255.0
    right = torch.rand(1, 3, args.height, args.width, device="cuda") * 255.0

    print(f"[INFO] PyTorch version: {torch.__version__}")
    print(f"[INFO] Export shape: left/right = [1, 3, {args.height}, {args.width}]")
    print(f"[INFO] Fixed recurrent iterations: {args.iters}")
    print(f"[INFO] ONNX opset: {args.opset}")

    with torch.inference_mode():
        output = export_model(left, right)
    print(f"[INFO] PyTorch output shape: {tuple(output.shape)}")
    if tuple(output.shape) != (1, 1, args.height, args.width):
        raise RuntimeError(f"Unexpected disparity shape: {tuple(output.shape)}")
    del output
    torch.cuda.empty_cache()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = dict(
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["leftImage", "rightImage"],
        output_names=["disparity"],
        dynamic_axes=None,  # fixed 1x3x1024x1280 graph, like the target use case
        training=torch.onnx.TrainingMode.EVAL,
        verbose=False,
    )

    # The official GGEV environment is based on PyTorch 2.4.1. The legacy
    # exporter is generally easier to diagnose for this model after replacing
    # custom operators. Newer PyTorch versions may also support dynamo=True.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    print(f"[INFO] Exporting to: {output_path}")
    with torch.inference_mode():
        torch.onnx.export(
            export_model,
            (left, right),
            str(output_path),
            **export_kwargs,
        )

    print(f"[OK] ONNX file created: {output_path.resolve()}")

    if args.check_onnx:
        import onnx

        graph = onnx.load(str(output_path), load_external_data=True)
        onnx.checker.check_model(graph)
        print("[OK] onnx.checker.check_model passed.")


if __name__ == "__main__":
    main()
