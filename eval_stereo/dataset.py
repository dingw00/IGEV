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
            split = item.get("split") if item.get("split") is not None else item.get("old_split")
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
            "dataset_type": "tea",
            "root": str(self.root),
            "num_views": len(self.records),
            "num_scenes": len(seeds),
            "batches": batches,
            "splits": splits,
            "skipped_missing": len(self.skipped_missing),
        }


def _parse_middlebury_calib(calib_path: Path) -> dict[str, Any]:
    """Parse Middlebury/ETH3D calib.txt for fx and baseline_m when present."""
    meta: dict[str, Any] = {}
    if not calib_path.is_file():
        return meta
    text = calib_path.read_text(encoding="utf-8", errors="ignore")
    m_cam = re.search(r"cam0\s*=\s*\[\s*([0-9eE.+\-]+)", text)
    if m_cam:
        try:
            meta["fx"] = float(m_cam.group(1))
        except ValueError:
            pass
    m_base = re.search(r"baseline\s*=\s*([0-9eE.+\-]+)", text)
    if m_base:
        try:
            # Middlebury calib.txt stores baseline in millimeters
            meta["baseline_m"] = float(m_base.group(1)) / 1000.0
        except ValueError:
            pass
    return meta


def _load_tiff_or_png_disp(path: Path) -> np.ndarray:
    """Load sub-pixel TIFF or PNG disparity map as float32 [H, W]."""
    if path.suffix.lower() in (".tif", ".tiff"):
        try:
            import cv2

            arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if arr is not None:
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                return np.asarray(arr, dtype=np.float32)
        except ImportError:
            pass
    with Image.open(path) as img:
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return np.asarray(arr, dtype=np.float32)


class _SimpleStereoDataset:
    """Shared base for external stereo benchmark datasets."""

    dataset_type: str = "generic"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.items: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self.items)

    def iter_samples(self, max_samples: int | None = None) -> Iterator[StereoSample]:
        total = len(self.items)
        if max_samples is not None and max_samples > 0:
            total = min(total, max_samples)
        for i in range(total):
            yield self[i]

    def summary(self) -> dict[str, Any]:
        batches = sorted({str(it.get("batch", self.dataset_type)) for it in self.items})
        splits = sorted({str(it["split"]) for it in self.items if it.get("split")})
        return {
            "dataset_type": self.dataset_type,
            "root": str(self.root),
            "num_views": len(self.items),
            "num_scenes": len(self.items),
            "batches": batches,
            "splits": splits,
            "skipped_missing": 0,
        }


class ETH3DStereoDataset(_SimpleStereoDataset):
    """Loader for ETH3D two-view stereo benchmark (im0.png, im1.png, disp0GT.pfm, mask0nocc.png)."""

    dataset_type = "eth3d"

    def __init__(self, root: str | Path) -> None:
        super().__init__(root)
        scene_dirs = sorted(
            p.parent
            for p in self.root.rglob("disp0GT.pfm")
            if (p.parent / "im0.png").is_file() and (p.parent / "im1.png").is_file()
        )
        if not scene_dirs:
            raise FileNotFoundError(f"No ETH3D stereo scenes found under: {self.root}")
        for idx, sdir in enumerate(scene_dirs):
            self.items.append(
                {
                    "sample_id": sdir.name,
                    "batch": "eth3d",
                    "seed": idx,
                    "angle": 0,
                    "split": "training",
                    "scene_dir": sdir,
                }
            )

    def __getitem__(self, index: int) -> StereoSample:
        it = self.items[index]
        sdir: Path = it["scene_dir"]
        left_rgb = _load_rgb(sdir / "im0.png")
        right_rgb = _load_rgb(sdir / "im1.png")
        disp_gt = read_pfm(sdir / "disp0GT.pfm")

        valid = np.isfinite(disp_gt) & (disp_gt > 0.0)
        masks: dict[str, np.ndarray] = {"valid": valid}
        nocc_path = sdir / "mask0nocc.png"
        if nocc_path.is_file():
            with Image.open(nocc_path) as img:
                nocc_arr = np.asarray(img.convert("L"), dtype=np.uint8)
            masks["consistent_diag"] = nocc_arr == 255

        meta = _parse_middlebury_calib(sdir / "calib.txt")
        return StereoSample(
            sample_id=it["sample_id"],
            batch=it["batch"],
            seed=it["seed"],
            angle=it["angle"],
            split=it["split"],
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            disp_gt=disp_gt,
            masks=masks,
            meta=meta,
        )


class MiddleburyStereoDataset(_SimpleStereoDataset):
    """Loader for Middlebury Eval3 stereo benchmark (trainingH/Q/F with disp0GT.pfm)."""

    dataset_type = "middlebury"

    def __init__(self, root: str | Path, split: str | None = None) -> None:
        super().__init__(root)
        search_root = self.root
        if split:
            candidate = self.root / "MiddEval3" / split
            if candidate.is_dir():
                search_root = candidate
            elif (self.root / split).is_dir():
                search_root = self.root / split
        elif (self.root / "MiddEval3" / "trainingH").is_dir():
            search_root = self.root / "MiddEval3" / "trainingH"

        scene_dirs = sorted(
            p.parent
            for p in search_root.rglob("disp0GT.pfm")
            if (p.parent / "im0.png").is_file() and (p.parent / "im1.png").is_file()
        )
        if not scene_dirs:
            raise FileNotFoundError(f"No Middlebury stereo scenes found under: {search_root}")

        split_name = search_root.name
        for idx, sdir in enumerate(scene_dirs):
            self.items.append(
                {
                    "sample_id": sdir.name,
                    "batch": "middlebury",
                    "seed": idx,
                    "angle": 0,
                    "split": split_name,
                    "scene_dir": sdir,
                }
            )

    def __getitem__(self, index: int) -> StereoSample:
        it = self.items[index]
        sdir: Path = it["scene_dir"]
        left_rgb = _load_rgb(sdir / "im0.png")
        right_rgb = _load_rgb(sdir / "im1.png")
        disp_gt = read_pfm(sdir / "disp0GT.pfm")

        valid = np.isfinite(disp_gt) & (disp_gt > 0.0)
        masks: dict[str, np.ndarray] = {"valid": valid}
        nocc_path = sdir / "mask0nocc.png"
        if nocc_path.is_file():
            with Image.open(nocc_path) as img:
                nocc_arr = np.asarray(img.convert("L"), dtype=np.uint8)
            masks["consistent_diag"] = nocc_arr == 255

        meta = _parse_middlebury_calib(sdir / "calib.txt")
        return StereoSample(
            sample_id=it["sample_id"],
            batch=it["batch"],
            seed=it["seed"],
            angle=it["angle"],
            split=it["split"],
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            disp_gt=disp_gt,
            masks=masks,
            meta=meta,
        )


class TartanAirStereoDataset(_SimpleStereoDataset):
    """Loader for TartanAir stereo pairs (image_left, image_right, depth_left -> disparity).

    TartanAir uses fixed pinhole intrinsics fx=320.0, fy=320.0, baseline=0.25m,
    so disparity_px = 80.0 / depth_m.
    """

    dataset_type = "tartanair"
    FX = 320.0
    BASELINE_M = 0.25

    def __init__(self, root: str | Path, max_disp: float | None = None) -> None:
        super().__init__(root)
        self.max_disp = max_disp
        left_files = sorted(self.root.rglob("*_left.png"))
        for idx, lpath in enumerate(left_files):
            if lpath.parent.name != "image_left":
                continue
            traj_dir = lpath.parent.parent
            stem = lpath.name[: -len("_left.png")]
            rpath = traj_dir / "image_right" / f"{stem}_right.png"
            dpath = traj_dir / "depth_left" / f"{stem}_left_depth.npy"
            if not (rpath.is_file() and dpath.is_file()):
                continue
            rel = lpath.relative_to(self.root).as_posix()
            traj_name = traj_dir.name
            difficulty = traj_dir.parent.name if traj_dir.parent != self.root else "default"
            self.items.append(
                {
                    "sample_id": f"{difficulty}/{traj_name}/{stem}",
                    "batch": difficulty,
                    "seed": idx,
                    "angle": 0,
                    "split": traj_name,
                    "left_path": lpath,
                    "right_path": rpath,
                    "depth_path": dpath,
                    "rel_path": rel,
                }
            )
        if not self.items:
            raise FileNotFoundError(
                f"No TartanAir stereo pairs (image_left/image_right/depth_left) found under: {self.root}"
            )

    def __getitem__(self, index: int) -> StereoSample:
        it = self.items[index]
        left_rgb = _load_rgb(it["left_path"])
        right_rgb = _load_rgb(it["right_path"])
        depth = np.asarray(np.load(it["depth_path"]), dtype=np.float32)

        valid_depth = np.isfinite(depth) & (depth > 0.1)
        disp_gt = np.zeros_like(depth, dtype=np.float32)
        disp_gt[valid_depth] = (self.FX * self.BASELINE_M) / depth[valid_depth]
        valid = valid_depth & np.isfinite(disp_gt) & (disp_gt > 0.0)
        if self.max_disp is not None:
            valid = valid & (disp_gt < float(self.max_disp))

        return StereoSample(
            sample_id=it["sample_id"],
            batch=it["batch"],
            seed=it["seed"],
            angle=it["angle"],
            split=it["split"],
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            disp_gt=disp_gt,
            masks={"valid": valid},
            meta={"fx": self.FX, "baseline_m": self.BASELINE_M},
            left_depth_m=depth,
        )


class PlantStereoDataset(_SimpleStereoDataset):
    """Loader for PlantStereo (PlantStereo2021/<crop>/<split>/{left_view,right_view,disp_high_acc})."""

    dataset_type = "plantstereo"

    def __init__(
        self,
        root: str | Path,
        splits: Sequence[str] | None = ("testing",),
        crops: Sequence[str] | None = None,
        use_high_acc: bool = True,
    ) -> None:
        super().__init__(root)
        self.use_high_acc = bool(use_high_acc)
        base = self.root / "PlantStereo2021" if (self.root / "PlantStereo2021").is_dir() else self.root

        split_filter = {s.lower() for s in splits} if splits else None
        crop_filter = {c.lower() for c in crops} if crops else None

        idx = 0
        for left_dir in sorted(base.rglob("left_view")):
            if not left_dir.is_dir():
                continue
            split_dir = left_dir.parent
            crop_dir = split_dir.parent
            split_name = split_dir.name
            crop_name = crop_dir.name
            if split_filter is not None and split_name.lower() not in split_filter:
                continue
            if crop_filter is not None and crop_name.lower() not in crop_filter:
                continue

            right_dir = split_dir / "right_view"
            disp_hi_dir = split_dir / "disp_high_acc"
            disp_lo_dir = split_dir / "disp"
            if not right_dir.is_dir():
                continue

            for lpath in sorted(left_dir.glob("*.png")):
                rpath = right_dir / lpath.name
                if not rpath.is_file():
                    continue
                dpath: Path | None = None
                if self.use_high_acc and (disp_hi_dir / f"{lpath.stem}.tiff").is_file():
                    dpath = disp_hi_dir / f"{lpath.stem}.tiff"
                elif self.use_high_acc and (disp_hi_dir / f"{lpath.stem}.tif").is_file():
                    dpath = disp_hi_dir / f"{lpath.stem}.tif"
                elif (disp_lo_dir / lpath.name).is_file():
                    dpath = disp_lo_dir / lpath.name
                if dpath is None:
                    continue

                self.items.append(
                    {
                        "sample_id": f"{crop_name}/{split_name}/{lpath.stem}",
                        "batch": crop_name,
                        "seed": idx,
                        "angle": 0,
                        "split": split_name,
                        "left_path": lpath,
                        "right_path": rpath,
                        "disp_path": dpath,
                    }
                )
                idx += 1

        if not self.items:
            raise FileNotFoundError(
                f"No PlantStereo pairs found under: {base} (splits={splits}, crops={crops})"
            )
        crop_items: dict[str, list[dict[str, Any]]] = {}
        for item in self.items:
            crop_items.setdefault(str(item["batch"]), []).append(item)
        self.items = [
            crop_items[crop][i]
            for i in range(max(len(items) for items in crop_items.values()))
            for crop in sorted(crop_items)
            if i < len(crop_items[crop])
        ]

    def __getitem__(self, index: int) -> StereoSample:
        it = self.items[index]
        left_rgb = _load_rgb(it["left_path"])
        right_rgb = _load_rgb(it["right_path"])
        disp_gt = _load_tiff_or_png_disp(it["disp_path"])
        valid = np.isfinite(disp_gt) & (disp_gt > 0.0)
        return StereoSample(
            sample_id=it["sample_id"],
            batch=it["batch"],
            seed=it["seed"],
            angle=it["angle"],
            split=it["split"],
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            disp_gt=disp_gt,
            masks={"valid": valid},
            meta={},
        )


def detect_dataset_type(root: str | Path) -> str:
    """Infer stereo dataset type from directory layout."""
    p = Path(root).resolve()
    if (p / "index.json").is_file():
        return "tea"
    if (p / "PlantStereo2021").is_dir() or any(p.rglob("left_view")):
        return "plantstereo"
    if any(p.rglob("*_left_depth.npy")):
        return "tartanair"
    if (p / "MiddEval3").is_dir() or "middlebury" in p.name.lower():
        return "middlebury"
    if any(p.rglob("disp0GT.pfm")):
        return "eth3d"
    raise ValueError(f"Could not auto-detect stereo dataset type for directory: {p}")


def create_dataset(
    root: str | Path,
    *,
    dataset_type: str = "auto",
    batches: Sequence[str] | None = None,
    splits: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    angles: Sequence[int] | None = None,
    load_depth: bool = False,
    strict_files: bool = True,
) -> TeaStereoDataset | _SimpleStereoDataset:
    """Create a dataset instance for Tea, ETH3D, Middlebury, TartanAir, or PlantStereo."""
    dtype = detect_dataset_type(root) if dataset_type == "auto" else dataset_type.lower()
    if dtype == "tea":
        return TeaStereoDataset(
            root=root,
            batches=batches,
            splits=splits,
            seeds=seeds,
            angles=angles,
            load_depth=load_depth,
            strict_files=strict_files,
        )
    if dtype == "eth3d":
        return ETH3DStereoDataset(root=root)
    if dtype == "middlebury":
        split_name = splits[0] if splits and len(splits) == 1 and splits[0] != "test" else None
        return MiddleburyStereoDataset(root=root, split=split_name)
    if dtype == "tartanair":
        return TartanAirStereoDataset(root=root)
    if dtype == "plantstereo":
        ps_splits = splits if splits and splits != ["test"] else ("testing",)
        ps_crops = batches if batches and batches != ["old_50"] else None
        return PlantStereoDataset(root=root, splits=ps_splits, crops=ps_crops)
    raise ValueError(f"Unsupported dataset_type: {dataset_type!r}")
