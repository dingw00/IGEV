"""Stereo disparity and depth accuracy metrics with stratified mask evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

MASK_REGIONS: tuple[str, ...] = (
    "all_valid",
    "plant",
    "ground",
    "consistent_diag",
    "inconsistent_diag",
)


def build_region_masks(masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Derive evaluation region masks, all intersected with ``valid``."""
    valid = np.asarray(masks["valid"], dtype=bool)
    regions: dict[str, np.ndarray] = {"all_valid": valid}
    if "plant" in masks:
        regions["plant"] = valid & np.asarray(masks["plant"], dtype=bool)
    if "ground" in masks:
        regions["ground"] = valid & np.asarray(masks["ground"], dtype=bool)
    if "consistent_diag" in masks:
        cons = np.asarray(masks["consistent_diag"], dtype=bool)
        regions["consistent_diag"] = valid & cons
        regions["inconsistent_diag"] = valid & (~cons)
    return regions


def _compute_region_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    *,
    fx: float | None = None,
    baseline_m: float | None = None,
    eval_depth: bool = False,
) -> dict[str, float | int | None]:
    count = int(mask.sum())
    if count == 0:
        return {
            "pixel_count": 0,
            "epe": None,
            "rmse": None,
            "median_ae": None,
            "p95_ae": None,
            "p99_ae": None,
            "max_ae": None,
            "bad_1px": None,
            "bad_2px": None,
            "bad_3px": None,
            "bad_5px": None,
            "d1_all": None,
        }

    p = pred[mask].astype(np.float64, copy=False)
    g = gt[mask].astype(np.float64, copy=False)
    abs_err = np.abs(p - g)

    # D1-all (KITTI definition): abs_err > 3px AND abs_err / |gt| > 5%
    rel_err = abs_err / np.maximum(np.abs(g), 1e-6)
    d1 = (abs_err > 3.0) & (rel_err > 0.05)

    res: dict[str, float | int | None] = {
        "pixel_count": count,
        "epe": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(abs_err * abs_err))),
        "median_ae": float(np.median(abs_err)),
        "p95_ae": float(np.percentile(abs_err, 95)),
        "p99_ae": float(np.percentile(abs_err, 99)),
        "max_ae": float(abs_err.max()),
        "bad_1px": float((abs_err > 1.0).mean() * 100.0),
        "bad_2px": float((abs_err > 2.0).mean() * 100.0),
        "bad_3px": float((abs_err > 3.0).mean() * 100.0),
        "bad_5px": float((abs_err > 5.0).mean() * 100.0),
        "d1_all": float(d1.mean() * 100.0),
    }

    if eval_depth and fx is not None and baseline_m is not None:
        pos = (p > 1e-3) & (g > 1e-3)
        if int(pos.sum()) > 0:
            fb_mm = float(fx) * float(baseline_m) * 1000.0
            z_pred_mm = fb_mm / p[pos]
            z_gt_mm = fb_mm / g[pos]
            z_err = np.abs(z_pred_mm - z_gt_mm)
            res["depth_mae_mm"] = float(z_err.mean())
            res["depth_rmse_mm"] = float(np.sqrt(np.mean(z_err * z_err)))
        else:
            res["depth_mae_mm"] = None
            res["depth_rmse_mm"] = None

    return res


def compute_sample_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    meta: dict[str, Any] | None = None,
    eval_depth: bool = False,
) -> dict[str, dict[str, float | int | None]]:
    """Compute disparity (and optional depth) metrics across all mask regions."""
    if pred.shape != gt.shape:
        raise ValueError(f"pred shape {pred.shape} != gt shape {gt.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("Predicted disparity contains NaN or Inf values.")

    fx = meta.get("fx") if meta else None
    baseline_m = meta.get("baseline_m") if meta else None
    region_masks = build_region_masks(masks)

    return {
        region: _compute_region_metrics(
            pred,
            gt,
            rmask,
            fx=fx,
            baseline_m=baseline_m,
            eval_depth=eval_depth,
        )
        for region, rmask in region_masks.items()
    }


def aggregate_metrics(
    per_sample_regions: list[dict[str, dict[str, float | int | None]]],
) -> dict[str, dict[str, float | int | None]]:
    """Aggregate per-sample metrics using pixel-weighted averages where exact,
    and view-averaged percentiles/max for order statistics."""
    if not per_sample_regions:
        return {}

    all_regions = [
        r for r in MASK_REGIONS if any(r in sample for sample in per_sample_regions)
    ]
    summary: dict[str, dict[str, float | int | None]] = {}

    for region in all_regions:
        rows = [
            s[region]
            for s in per_sample_regions
            if region in s and (s[region].get("pixel_count") or 0) > 0
        ]
        if not rows:
            summary[region] = {"pixel_count": 0, "num_views": 0}
            continue

        weights = np.array([int(r["pixel_count"]) for r in rows], dtype=np.float64)
        total_px = float(weights.sum())

        def wavg(key: str) -> float | None:
            pairs = [(r[key], w) for r, w in zip(rows, weights) if r.get(key) is not None]
            if not pairs:
                return None
            tw = sum(w for _, w in pairs)
            return float(sum(v * w for v, w in pairs) / tw)

        def wrmse(key: str) -> float | None:
            pairs = [(r[key], w) for r, w in zip(rows, weights) if r.get(key) is not None]
            if not pairs:
                return None
            tw = sum(w for _, w in pairs)
            return float(np.sqrt(sum((v * v) * w for v, w in pairs) / tw))

        def mean_views(key: str) -> float | None:
            vals = [r[key] for r in rows if r.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        max_vals = [r["max_ae"] for r in rows if r.get("max_ae") is not None]

        agg: dict[str, float | int | None] = {
            "num_views": len(rows),
            "pixel_count": int(total_px),
            "epe": wavg("epe"),
            "rmse": wrmse("rmse"),
            "median_ae": mean_views("median_ae"),
            "p95_ae": mean_views("p95_ae"),
            "p99_ae": mean_views("p99_ae"),
            "max_ae": float(max(max_vals)) if max_vals else None,
            "bad_1px": wavg("bad_1px"),
            "bad_2px": wavg("bad_2px"),
            "bad_3px": wavg("bad_3px"),
            "bad_5px": wavg("bad_5px"),
            "d1_all": wavg("d1_all"),
        }
        if any("depth_mae_mm" in r for r in rows):
            agg["depth_mae_mm"] = wavg("depth_mae_mm")
            agg["depth_rmse_mm"] = wrmse("depth_rmse_mm")

        summary[region] = agg

    return summary
