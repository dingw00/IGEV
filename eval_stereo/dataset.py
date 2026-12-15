"""Dataset loader for the synthetic 3D tea stereo dataset."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ViewRecord:
    """Lightweight index entry describing one stereo view on disk."""

    sample_id: str
    batch: str
    seed: int
    angle: int
    split: str | None
    view_dir: Path


@dataclass
class StereoSample:
    """Loaded stereo pair, ground-truth disparity, masks, and camera metadata."""

    sample_id: str
    batch: str
    seed: int
    angle: int
    split: str | None
    left_rgb: np.ndarray          # uint8 [H, W, 3], RGB
    right_rgb: np.ndarray         # uint8 [H, W, 3], RGB
    disp_gt: np.ndarray           # float32 [H, W], disparity in pixels
    masks: dict[str, np.ndarray]  # bool [H, W]: valid, plant, ground, consistent_diag
    meta: dict[str, Any] = field(default_factory=dict)
    left_depth_m: np.ndarray | None = None
    right_depth_m: np.ndarray | None = None


def read_pfm(path: Path) -> np.ndarray:
    """Read a grayscale PFM file into a float32 [H, W] array."""
    with path.open("rb") as f:
        header = f.readline().decode("ascii").rstrip()
        if header not in ("Pf", "PF"):
            raise ValueError(f"Unsupported PFM header {header!r} in {path}")
        dim_line = f.readline().decode("ascii").strip()
        match = re.match(r"^(\d+)\s+(\d+)$", dim_line)
        if not match:
            raise ValueError(f"Malformed PFM dimensions {dim_line!r} in {path}")
        width, height = int(match.group(1)), int(match.group(2))
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, f"{endian}f")
    channels = 3 if header == "PF" else 1
    shape = (height, width, channels) if channels == 3 else (height, width)
    array = np.reshape(data, shape)
    return np.ascontiguousarray(np.flipud(array), dtype=np.float32)


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _load_binary_mask(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.uint8)
    return arr > 0


class TeaStereoDataset:
    """Index-backed reader for ``tea_stereo_250_scenes_*`` datasets.

    The loader returns raw RGB uint8 images, float32 disparity in pixels,
    boolean masks, and parsed metadata without applying model-specific
    preprocessing.
    """

    def __init__(
        self,
        root: str | Path,
        batches: Sequence[str] | None = None,
        splits: Sequence[str] | None = None,
        seeds: Sequence[int] | None = None,
        angles: Sequence[int] | None = None,
        load_depth: bool = False,
        strict_files: bool = True,
    ) -> None:
        self.root = Path(root).resolve()
        self.index_path = self.root / "index.json"
        if not self.index_path.is_file():
            raise FileNotFoundError(f"Dataset index.json not found at: {self.index_path}")

        self.load_depth = bool(load_depth)
        self.strict_files = bool(strict_files)

        raw_index = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.description: str = raw_index.get("description", "")
        self.notes: list[str] = list(raw_index.get("notes", []))

        batch_filter = set(batches) if batches else None
        split_filter = set(splits) if splits else None
        seed_filter = {int(s) for s in seeds} if seeds else None
        angle_filter = {int(a) for a in angles} if angles else None

        records: list[ViewRecord] = []
        skipped_missing: list[str] = []

        for item in raw_index.get("views", []):
            batch = str(item["batch"])
            seed = int(item["seed"])
            angle = int(item["angle"])
            split = item.get("old_split")
            rel_path = str(item["path"])

            if batch_filter is not None and batch not in batch_filter:
                continue
            if split_filter is not None and split not in split_filter:
                continue
            if seed_filter is not None and seed not in seed_filter:
                continue
            if angle_filter is not None and angle not in angle_filter:
                continue

            view_dir = self.root / Path(rel_path)
            if not self._has_required_files(view_dir):
                if self.strict_files:
                    raise FileNotFoundError(
                        f"Missing required stereo files in view directory: {view_dir}"
                    )
                skipped_missing.append(rel_path)
                continue

            records.append(
                ViewRecord(
                    sample_id=rel_path.replace("\\", "/"),
                    batch=batch,
                    seed=seed,
                    angle=angle,
                    split=split,
                    view_dir=view_dir,
                )
            )

        self.records: list[ViewRecord] = records
        self.skipped_missing: list[str] = skipped_missing

    @staticmethod
    def _has_required_files(view_dir: Path) -> bool:
        sample_dir = view_dir / "sample"
        has_disp = (sample_dir / "disp_px.npy").is_file() or (sample_dir / "disp_px.pfm").is_file()
        return (
            view_dir.is_dir()
            and (sample_dir / "left.png").is_file()
            and (sample_dir / "right.png").is_file()
            and (sample_dir / "valid.png").is_file()
            and has_disp
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> StereoSample:
        rec = self.records[index]
        view_dir = rec.view_dir
        sample_dir = view_dir / "sample"

        left_rgb = _load_rgb(sample_dir / "left.png")
        right_rgb = _load_rgb(sample_dir / "right.png")
        if left_rgb.shape != right_rgb.shape:
            raise ValueError(
                f"Left/right shape mismatch for {rec.sample_id}: "
                f"{left_rgb.shape} vs {right_rgb.shape}"
            )

        disp_npy = sample_dir / "disp_px.npy"
        if disp_npy.is_file():
            disp_gt = np.asarray(np.load(disp_npy), dtype=np.float32)
        else:
            disp_gt = read_pfm(sample_dir / "disp_px.pfm")

        h, w = left_rgb.shape[:2]
        if disp_gt.shape != (h, w):
            raise ValueError(
                f"Disparity shape mismatch for {rec.sample_id}: "
                f"expected {(h, w)}, got {disp_gt.shape}"
            )

        masks: dict[str, np.ndarray] = {
            "valid": _load_binary_mask(sample_dir / "valid.png"),
        }
        optional_masks = {
            "plant": view_dir / "left_plant.png",
            "ground": view_dir / "left_ground.png",
            "consistent_diag": sample_dir / "visible_consistent_diagnostic.png",
        }
        for name, mpath in optional_masks.items():
            if mpath.is_file():
                masks[name] = _load_binary_mask(mpath)

        # Ensure finite GT pixels inside valid mask
        masks["valid"] = masks["valid"] & np.isfinite(disp_gt)

        meta: dict[str, Any] = {}
        meta_path = sample_dir / "metadata.json"
        if not meta_path.is_file():
            meta_path = view_dir / "metadata.json"
        if meta_path.is_file():
            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key in (
                "status",
                "resolution",
                "fx",
                "fy",
                "cx",
                "cy",
                "baseline_m",
                "depth_semantics",
                "opencv_rectified_pinhole",
                "calibration_sha256",
            ):
                if key in raw_meta:
                    meta[key] = raw_meta[key]

        report_path = sample_dir / "report.json"
        if report_path.is_file():
            raw_report = json.loads(report_path.read_text(encoding="utf-8"))
            if "max_disp_exclusive" in raw_report:
                meta["max_disp_exclusive"] = raw_report["max_disp_exclusive"]
            if "status" in raw_report:
                meta["report_status"] = raw_report["status"]

        left_depth_m: np.ndarray | None = None
        right_depth_m: np.ndarray | None = None
        if self.load_depth:
            ld_path = sample_dir / "left_depth_m.npy"
            rd_path = sample_dir / "right_depth_m.npy"
            if ld_path.is_file():
                left_depth_m = np.asarray(np.load(ld_path), dtype=np.float32)
            if rd_path.is_file():
                right_depth_m = np.asarray(np.load(rd_path), dtype=np.float32)

        return StereoSample(
            sample_id=rec.sample_id,
            batch=rec.batch,
            seed=rec.seed,
            angle=rec.angle,
            split=rec.split,
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            disp_gt=disp_gt,
            masks=masks,
            meta=meta,
            left_depth_m=left_depth_m,
            right_depth_m=right_depth_m,
        )

    def iter_samples(self, max_samples: int | None = None) -> Iterator[StereoSample]:
        total = len(self.records)
        if max_samples is not None and max_samples > 0:
            total = min(total, max_samples)
        for i in range(total):
            yield self[i]

    def summary(self) -> dict[str, Any]:
        seeds = sorted({r.seed for r in self.records})
        batches = sorted({r.batch for r in self.records})
        splits = sorted({r.split for r in self.records if r.split is not None})
        return {
            "root": str(self.root),
            "num_views": len(self.records),
            "num_scenes": len(seeds),
            "batches": batches,
            "splits": splits,
            "skipped_missing": len(self.skipped_missing),
        }
