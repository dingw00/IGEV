"""Synthetic 3D tea stereo matching evaluation framework."""

from .dataset import StereoSample, TeaStereoDataset, ViewRecord
from .metrics import MASK_REGIONS, compute_sample_metrics, aggregate_metrics
from .preprocessors import PreprocessSpec, StereoPreprocessor, get_default_spec

__all__ = [
    "MASK_REGIONS",
    "PreprocessSpec",
    "StereoPreprocessor",
    "StereoSample",
    "TeaStereoDataset",
    "ViewRecord",
    "aggregate_metrics",
    "compute_sample_metrics",
    "get_default_spec",
]
