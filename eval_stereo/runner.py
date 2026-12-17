"""Evaluation runner: warmup, timed inference, stratified metrics, reports, and visualization."""

from __future__ import annotations

import csv
import gc
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .backends import create_backend
from .dataset import StereoSample, TeaStereoDataset
from .metrics import MASK_REGIONS, aggregate_metrics, compute_sample_metrics
from .preprocessors import PreprocessSpec, StereoPreprocessor


@dataclass(frozen=True)
class ModelTarget:
    """One model entry to evaluate."""

    name: str
    family: str
    path: Path
    spec: PreprocessSpec
    repo_path: Path | None = None


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def _save_error_visualization(
    out_path: Path,
    sample: StereoSample,
    pred: np.ndarray,
    epe_val: float,
) -> None:
    import cv2

    gt = sample.disp_gt
    valid = sample.masks["valid"]
    h, w = gt.shape

    # Normalize disparity maps using shared valid GT range
    valid_gt = gt[valid]
    vmin = float(np.percentile(valid_gt, 1)) if valid_gt.size else 0.0
    vmax = float(np.percentile(valid_gt, 99)) if valid_gt.size else 192.0
    vmax = max(vmax, vmin + 1.0)

    def colorize_disp(arr: np.ndarray) -> np.ndarray:
        norm = np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        cm = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
        cm[~valid] = 0
        return cm

    abs_err = np.abs(pred - gt)
    err_norm = np.clip(abs_err / 10.0, 0.0, 1.0)  # saturate at 10 px
    err_cm = cv2.applyColorMap((err_norm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    err_cm[~valid] = 0

    left_bgr = cv2.cvtColor(sample.left_rgb, cv2.COLOR_RGB2BGR)
    gt_cm = colorize_disp(gt)
    pred_cm = colorize_disp(pred)

    # Downscale each quadrant by 2x for large images; keep 1x for smaller images
    qw, qh = (w // 2, h // 2) if w >= 900 else (w, h)
    panels = [
        ("Left RGB", cv2.resize(left_bgr, (qw, qh))),
        (f"GT Disparity [{vmin:.1f}, {vmax:.1f}]px", cv2.resize(gt_cm, (qw, qh))),
        ("Pred Disparity", cv2.resize(pred_cm, (qw, qh))),
        (f"Abs Error (0-10px) | EPE={epe_val:.3f}px", cv2.resize(err_cm, (qw, qh))),
    ]
    for label, img in panels:
        cv2.putText(
            img,
            label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    top = np.hstack([panels[0][1], panels[1][1]])
    bot = np.hstack([panels[2][1], panels[3][1]])
    grid = np.vstack([top, bot])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def _write_per_view_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(val: float | int | None, digits: int = 3) -> str:
    if val is None:
        return "-"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def _write_comparison_markdown(
    md_path: Path,
    dataset_summary: dict[str, Any],
    model_results: list[dict[str, Any]],
) -> None:
    has_plant = any("plant" in r["metrics"] for r in model_results)
    has_nocc = any("consistent_diag" in r["metrics"] for r in model_results)

    lines: list[str] = [
        "# 双目匹配模型测评对比报告",
        "",
        "## 数据集子集",
        f"- 类型：`{dataset_summary.get('dataset_type', 'tea')}`",
        f"- 路径：`{dataset_summary['root']}`",
        f"- 批次：`{dataset_summary['batches']}` | 划分：`{dataset_summary['splits'] or ['all']}`",
        f"- 场景数：`{dataset_summary['num_scenes']}` | 视角数：`{dataset_summary['num_views']}`",
        "",
    ]

    if has_plant:
        lines.extend(
            [
                "## 综合性能对比（核心区域：`all_valid` 与 `plant` 茶叶冠层）",
                "",
                "| 模型 | 族 | 格式 | 均耗时 (ms) | FPS | All EPE (px) | All Bad3 (%) | All D1 (%) | Plant EPE (px) | Plant Bad3 (%) | Plant D1 (%) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for res in model_results:
            agg = res["metrics"]
            all_v = agg.get("all_valid", {})
            plant = agg.get("plant", {})
            lat = res["latency_ms"]
            lines.append(
                f"| {res['name']} | {res['family']} | {res['backend']['backend_type']} "
                f"| {_fmt(lat.get('mean'), 2)} | {_fmt(lat.get('fps'), 2)} "
                f"| {_fmt(all_v.get('epe'))} | {_fmt(all_v.get('bad_3px'), 2)} | {_fmt(all_v.get('d1_all'), 2)} "
                f"| {_fmt(plant.get('epe'))} | {_fmt(plant.get('bad_3px'), 2)} | {_fmt(plant.get('d1_all'), 2)} |"
            )
    elif has_nocc:
        lines.extend(
            [
                "## 综合性能对比（`all_valid` 全有效区与 `consistent_diag` 非遮挡区）",
                "",
                "| 模型 | 族 | 格式 | 均耗时 (ms) | FPS | All EPE (px) | All Bad1 (%) | All Bad2 (%) | All Bad3 (%) | Nocc EPE (px) | Nocc Bad1 (%) | Nocc Bad2 (%) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for res in model_results:
            agg = res["metrics"]
            all_v = agg.get("all_valid", {})
            nocc = agg.get("consistent_diag", {})
            lat = res["latency_ms"]
            lines.append(
                f"| {res['name']} | {res['family']} | {res['backend']['backend_type']} "
                f"| {_fmt(lat.get('mean'), 2)} | {_fmt(lat.get('fps'), 2)} "
                f"| {_fmt(all_v.get('epe'))} | {_fmt(all_v.get('bad_1px'), 2)} | {_fmt(all_v.get('bad_2px'), 2)} | {_fmt(all_v.get('bad_3px'), 2)} "
                f"| {_fmt(nocc.get('epe'))} | {_fmt(nocc.get('bad_1px'), 2)} | {_fmt(nocc.get('bad_2px'), 2)} |"
            )
    else:
        lines.extend(
            [
                "## 综合性能对比（`all_valid` 全有效区）",
                "",
                "| 模型 | 族 | 格式 | 均耗时 (ms) | FPS | All EPE (px) | RMSE (px) | Bad1 (%) | Bad2 (%) | Bad3 (%) | D1 (%) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for res in model_results:
            agg = res["metrics"]
            all_v = agg.get("all_valid", {})
            lat = res["latency_ms"]
            lines.append(
                f"| {res['name']} | {res['family']} | {res['backend']['backend_type']} "
                f"| {_fmt(lat.get('mean'), 2)} | {_fmt(lat.get('fps'), 2)} "
                f"| {_fmt(all_v.get('epe'))} | {_fmt(all_v.get('rmse'))} "
                f"| {_fmt(all_v.get('bad_1px'), 2)} | {_fmt(all_v.get('bad_2px'), 2)} | {_fmt(all_v.get('bad_3px'), 2)} | {_fmt(all_v.get('d1_all'), 2)} |"
            )

    lines.extend(["", "## 分掩码区域详细指标", ""])
    for region in MASK_REGIONS:
        if not any(region in r["metrics"] for r in model_results):
            continue
        lines.extend(
            [
                f"### 区域：`{region}`",
                "",
                "| 模型 | EPE (px) | RMSE (px) | Median (px) | P95 (px) | Bad-1px (%) | Bad-2px (%) | Bad-3px (%) | D1-all (%) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for res in model_results:
            m = res["metrics"].get(region, {})
            lines.append(
                f"| {res['name']} | {_fmt(m.get('epe'))} | {_fmt(m.get('rmse'))} "
                f"| {_fmt(m.get('median_ae'))} | {_fmt(m.get('p95_ae'))} "
                f"| {_fmt(m.get('bad_1px'), 2)} | {_fmt(m.get('bad_2px'), 2)} "
                f"| {_fmt(m.get('bad_3px'), 2)} | {_fmt(m.get('d1_all'), 2)} |"
            )
        lines.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_models(
    dataset: TeaStereoDataset,
    targets: list[ModelTarget],
    output_dir: Path,
    *,
    max_samples: int | None = None,
    device: str = "cuda:0",
    ort_provider: str = "cuda",
    allow_tf32: bool = False,
    iters: int = 32,
    mixed_precision: bool = False,
    warmup: int = 2,
    eval_depth: bool = False,
    save_vis: int = 0,
    save_pred: bool = False,
) -> dict[str, Any]:
    """Run evaluation for one or more models and persist JSON/CSV/Markdown reports."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    total_samples = len(dataset)
    if max_samples is not None and max_samples > 0:
        total_samples = min(total_samples, max_samples)
    if total_samples == 0:
        raise ValueError("Dataset selection is empty (0 views matched filters).")

    dataset_summary = dataset.summary()
    dataset_summary["evaluated_views"] = total_samples

    all_model_results: list[dict[str, Any]] = []

    for target in targets:
        print(f"\n[EVAL] Loading model '{target.name}' ({target.family}) from {target.path}")
        backend = create_backend(
            target.path,
            target.family,
            device=device,
            ort_provider=ort_provider,
            allow_tf32=allow_tf32,
            iters=iters,
            mixed_precision=mixed_precision,
            repo_path=target.repo_path,
        )
        preprocessor = StereoPreprocessor(target.spec)
        safe_name = _sanitize_name(target.name)

        latencies_ms: list[float] = []
        per_sample_regions: list[dict[str, dict[str, float | int | None]]] = []
        per_view_rows: list[dict[str, Any]] = []
        # Track top-K worst samples for optional visualization: (epe, sample_index, pred)
        worst_candidates: list[tuple[float, int, np.ndarray]] = []
        peak_gpu_mem_mb: float | None = None
        resized_warning_printed = False

        try:
            # Optional GPU peak memory reset
            torch_mod = None
            try:
                import torch as torch_mod  # type: ignore[no-redef]

                if torch_mod.cuda.is_available():
                    torch_mod.cuda.reset_peak_memory_stats()
            except ImportError:
                torch_mod = None

            # Warmup on first sample
            first_sample = dataset[0]
            w_left, w_right, _ = preprocessor.preprocess(
                first_sample.left_rgb, first_sample.right_rgb, fixed_hw=backend.fixed_hw
            )
            if warmup > 0:
                print(f"[EVAL] Warmup x{warmup} ...")
                backend.warmup(w_left, w_right, runs=warmup)

            for idx, sample in enumerate(dataset.iter_samples(max_samples=total_samples)):
                left_in, right_in, tmeta = preprocessor.preprocess(
                    sample.left_rgb, sample.right_rgb, fixed_hw=backend.fixed_hw
                )
                if tmeta.was_resized and not resized_warning_printed:
                    print(
                        f"[WARN] Model '{target.name}' resized input from "
                        f"{tmeta.orig_width}x{tmeta.orig_height} to "
                        f"{tmeta.resized_width}x{tmeta.resized_height}; "
                        f"disparity scaled by {tmeta.width_scale:.4f}."
                    )
                    resized_warning_printed = True

                t0 = time.perf_counter()
                raw_pred = backend.infer(left_in, right_in)
                t1 = time.perf_counter()
                elapsed_ms = (t1 - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                pred = preprocessor.postprocess(raw_pred, tmeta)
                region_metrics = compute_sample_metrics(
                    pred,
                    sample.disp_gt,
                    sample.masks,
                    meta=sample.meta,
                    eval_depth=eval_depth,
                )
                per_sample_regions.append(region_metrics)

                all_v = region_metrics["all_valid"]
                plant_v = region_metrics.get("plant", {})
                ground_v = region_metrics.get("ground", {})
                cons_v = region_metrics.get("consistent_diag", {})
                incons_v = region_metrics.get("inconsistent_diag", {})

                per_view_rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "batch": sample.batch,
                        "seed": sample.seed,
                        "angle": sample.angle,
                        "split": sample.split or "",
                        "latency_ms": round(elapsed_ms, 3),
                        "all_epe": all_v.get("epe"),
                        "all_rmse": all_v.get("rmse"),
                        "all_bad_1px": all_v.get("bad_1px"),
                        "all_bad_3px": all_v.get("bad_3px"),
                        "all_d1": all_v.get("d1_all"),
                        "plant_epe": plant_v.get("epe"),
                        "plant_bad_3px": plant_v.get("bad_3px"),
                        "plant_d1": plant_v.get("d1_all"),
                        "ground_epe": ground_v.get("epe"),
                        "consistent_epe": cons_v.get("epe"),
                        "inconsistent_epe": incons_v.get("epe"),
                    }
                )

                if save_pred:
                    pred_path = output_dir / "preds" / safe_name / f"{sample.sample_id.replace('/', '_')}.npy"
                    pred_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(pred_path, pred)

                if save_vis > 0 and all_v.get("epe") is not None:
                    epe_val = float(all_v["epe"])
                    if len(worst_candidates) < save_vis:
                        worst_candidates.append((epe_val, idx, pred))
                        worst_candidates.sort(key=lambda x: x[0], reverse=True)
                    elif epe_val > worst_candidates[-1][0]:
                        worst_candidates[-1] = (epe_val, idx, pred)
                        worst_candidates.sort(key=lambda x: x[0], reverse=True)

                if (idx + 1) % 10 == 0 or (idx + 1) == total_samples:
                    print(
                        f"  [{idx + 1}/{total_samples}] {sample.sample_id} | "
                        f"{elapsed_ms:.1f} ms | all_EPE={_fmt(all_v.get('epe'))} px | "
                        f"plant_EPE={_fmt(plant_v.get('epe'))} px"
                    )

            if torch_mod is not None and torch_mod.cuda.is_available():
                peak_gpu_mem_mb = round(
                    torch_mod.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2
                )

            # Save Top-K worst error visualizations
            for rank, (epe_val, sidx, pred_arr) in enumerate(worst_candidates, start=1):
                sample = dataset[sidx]
                vis_name = f"rank{rank:02d}_{sample.sample_id.replace('/', '_')}.png"
                _save_error_visualization(
                    output_dir / "vis" / safe_name / vis_name,
                    sample,
                    pred_arr,
                    epe_val,
                )

            agg = aggregate_metrics(per_sample_regions)
            lat_arr = np.array(latencies_ms, dtype=np.float64)
            mean_ms = float(lat_arr.mean())
            latency_summary = {
                "mean": mean_ms,
                "median": float(np.median(lat_arr)),
                "p95": float(np.percentile(lat_arr, 95)),
                "min": float(lat_arr.min()),
                "max": float(lat_arr.max()),
                "fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
            }

            _write_per_view_csv(output_dir / f"{safe_name}_per_view.csv", per_view_rows)

            all_model_results.append(
                {
                    "name": target.name,
                    "family": target.family,
                    "backend": backend.info(),
                    "preprocess": asdict(target.spec),
                    "latency_ms": latency_summary,
                    "peak_torch_gpu_mem_mb": peak_gpu_mem_mb,
                    "metrics": agg,
                }
            )
        finally:
            backend.close()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    report = {
        "dataset": dataset_summary,
        "models": all_model_results,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_comparison_markdown(output_dir / "comparison.md", dataset_summary, all_model_results)
    print(f"\n[DONE] Reports saved to: {output_dir}")
    return report
