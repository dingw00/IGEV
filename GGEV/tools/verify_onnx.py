#!/usr/bin/env python3
"""Check the delivered GGEV ONNX graph and optionally run one stereo pair."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
DEFAULT_MODEL = PACKAGE / "models" / "GGEV_it32_1280_1024.onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_contract(value) -> tuple[str, list[int | str]]:
    dims: list[int | str] = []
    for dim in value.type.tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.dim_value else dim.dim_param)
    return value.name, dims


def load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    if image.shape != (1024, 1280, 3):
        raise ValueError(f"{path} must be 1280x1024, got {image.shape[1]}x{image.shape[0]}")
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--run", action="store_true", help="run the bundled stereo pair")
    parser.add_argument("--provider", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--left", type=Path, default=PACKAGE / "test_data" / "HY_Left.png")
    parser.add_argument("--right", type=Path, default=PACKAGE / "test_data" / "HY_Right.png")
    parser.add_argument("--output", type=Path, default=PACKAGE / "output" / "disparity.npy")
    args = parser.parse_args()

    graph = onnx.load(str(args.model), load_external_data=True)
    onnx.checker.check_model(graph)
    print(f"[OK] onnx.checker: {args.model}")
    print(f"SHA256: {sha256(args.model)}")
    print("opset:", [(item.domain or "ai.onnx", item.version) for item in graph.opset_import])
    print("inputs:", [tensor_contract(item) for item in graph.graph.input])
    print("outputs:", [tensor_contract(item) for item in graph.graph.output])
    custom_domains = sorted({node.domain for node in graph.graph.node if node.domain})
    print("custom operator domains:", custom_domains or "none")

    if not args.run:
        return

    import onnxruntime as ort

    requested = "CUDAExecutionProvider" if args.provider == "cuda" else "CPUExecutionProvider"
    session = ort.InferenceSession(str(args.model), providers=[requested])
    if requested not in session.get_providers():
        raise RuntimeError(
            f"requested {requested}, but active providers are {session.get_providers()}"
        )
    left = load_rgb(args.left)
    right = load_rgb(args.right)
    disparity = session.run(
        ["disparity"], {"leftImage": left, "rightImage": right}
    )[0]
    if disparity.shape != (1, 1, 1024, 1280) or not np.isfinite(disparity).all():
        raise RuntimeError(f"invalid output: shape={disparity.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, disparity)
    print(
        f"[OK] inference: shape={disparity.shape}, "
        f"range=[{disparity.min():.3f}, {disparity.max():.3f}], "
        f"saved={args.output}"
    )


if __name__ == "__main__":
    main()

