#!/usr/bin/env python3
"""CLI entrypoint for evaluating GGEV, IGEV, and FFLO stereo models on the 3D tea dataset."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from .dataset import create_dataset
from .preprocessors import get_default_spec
from .runner import ModelTarget, evaluate_models

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "tea_stereo_250_scenes_20261211_094613"
VALID_FAMILIES = ("ggev", "igev", "fflo")


def parse_model_spec(raw: str) -> tuple[str, str, Path]:
    """Parse ``<family>:<path>`` or ``<name>:<family>:<path>`` safely on Windows paths."""
    parts = raw.split(":", 1)
    if len(parts) < 2:
        raise ValueError(
            f"Invalid --model spec {raw!r}. Use '<family>:<path>' or '<name>:<family>:<path>'."
        )

    first_lower = parts[0].strip().lower()
    if first_lower in VALID_FAMILIES:
        family = first_lower
        path_str = parts[1].strip()
        path = Path(path_str)
        name = path.stem
        return name, family, path

    subparts = parts[1].split(":", 1)
    if len(subparts) == 2 and subparts[0].strip().lower() in VALID_FAMILIES:
        name = parts[0].strip()
        family = subparts[0].strip().lower()
        path = Path(subparts[1].strip())
        return name, family, path

    raise ValueError(
        f"Invalid --model spec {raw!r}. Family must be one of {VALID_FAMILIES}."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate GGEV / IGEV / FFLO stereo models on the synthetic 3D tea dataset."
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec: '<family>:<path>' or '<name>:<family>:<path>' (repeatable). "
        "family in {ggev, igev, fflo}; format auto-detected from extension (.pth/.onnx/.engine).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET,
        help="Dataset root directory (tea, eth3d, middlebury, tartanair, or plantstereo).",
    )
    parser.add_argument(
        "--dataset-type",
        choices=("auto", "tea", "eth3d", "middlebury", "tartanair", "plantstereo"),
        default="auto",
        help="Dataset format (default: auto-detect from directory layout).",
    )
    parser.add_argument(
        "--batches",
        nargs="+",
        default=["old_50"],
        help="Dataset batches to include (default: old_50).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test"],
        help="Dataset splits to include when --all-splits is not set (default: test).",
    )
    parser.add_argument(
        "--all-splits",
        action="store_true",
        help="Ignore --splits and evaluate all views in selected batches (required for new_200).",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Filter by scene seeds.")
    parser.add_argument("--angles", nargs="+", type=int, default=None, help="Filter by azimuth angles.")
    parser.add_argument("--max-samples", type=int, default=0, help="Limit number of views (0 = all).")
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip views whose files are missing on disk instead of raising an error.",
    )

    # Runtime / backend options
    parser.add_argument("--device", default="cuda:0", help="CUDA device or 'cpu'.")
    parser.add_argument(
        "--ort-provider",
        choices=("cuda", "cpu"),
        default="cuda",
        help="ONNX Runtime execution provider (default: cuda).",
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="Allow TF32 math (disabled by default for strict FP32 parity).",
    )
    parser.add_argument("--iters", type=int, default=32, help="PyTorch recurrent iterations.")
    parser.add_argument("--mixed-precision", action="store_true", help="Enable PyTorch AMP.")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup runs before timing.")
    parser.add_argument(
        "--eval-depth",
        action="store_true",
        help="Also compute metric depth MAE/RMSE (mm) using per-view fx and baseline_m.",
    )

    # Optional preprocessing overrides
    parser.add_argument("--color-mode", choices=("RGB", "BGR"), default=None)
    parser.add_argument(
        "--input-scale",
        choices=("raw_255", "zero_one", "minus_one_one", "imagenet"),
        default=None,
    )
    parser.add_argument("--resize-width", type=int, default=None)
    parser.add_argument("--resize-height", type=int, default=None)

    # Optional PyTorch repo overrides
    parser.add_argument("--ggev-repo", type=Path, default=None)
    parser.add_argument("--igev-repo", type=Path, default=None)
    parser.add_argument("--fflo-repo", type=Path, default=None)

    # Output options
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-vis", type=int, default=0, help="Save top-K worst error visualizations.")
    parser.add_argument("--save-pred", action="store_true", help="Save per-view disparity .npy predictions.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    splits = None if args.all_splits else args.splits
    dataset = create_dataset(
        root=args.dataset_root,
        dataset_type=args.dataset_type,
        batches=args.batches,
        splits=splits,
        seeds=args.seeds,
        angles=args.angles,
        load_depth=False,
        strict_files=not args.skip_missing,
    )
    print(f"[DATA] Loaded dataset: {dataset.summary()}")

    repo_map = {
        "ggev": args.ggev_repo,
        "igev": args.igev_repo,
        "fflo": args.fflo_repo,
    }

    targets: list[ModelTarget] = []
    for raw_spec in args.model:
        name, family, path = parse_model_spec(raw_spec)
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        spec = get_default_spec(
            family,
            color_mode=args.color_mode,
            scale_mode=args.input_scale,
            target_height=args.resize_height,
            target_width=args.resize_width,
        )
        targets.append(
            ModelTarget(
                name=name,
                family=family,
                path=path,
                spec=spec,
                repo_path=repo_map[family],
            )
        )

    out_dir = args.output_dir
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REPO_ROOT / "eval_results" / f"eval_{stamp}"

    evaluate_models(
        dataset=dataset,
        targets=targets,
        output_dir=out_dir,
        max_samples=args.max_samples if args.max_samples > 0 else None,
        device=args.device,
        ort_provider=args.ort_provider,
        allow_tf32=args.allow_tf32,
        iters=args.iters,
        mixed_precision=args.mixed_precision,
        warmup=args.warmup,
        eval_depth=args.eval_depth,
        save_vis=args.save_vis,
        save_pred=args.save_pred,
    )


if __name__ == "__main__":
    main()
