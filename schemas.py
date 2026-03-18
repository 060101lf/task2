from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TransformConfig:
    depth_contact_threshold: float = 1e-6
    marker_contact_threshold: float = 0.25
    alpha_m_y: float = 1.0
    beta_m_y: float = 1.0
    use_theta_alignment: bool = False
    use_phi_alignment: bool = False


@dataclass
class FeatureConfig:
    transform: TransformConfig = field(default_factory=TransformConfig)
    dynamic_window: int = 5
    include_auxiliary: bool = True


@dataclass
class CalibrationParams:
    mu0: List[float]
    sigma0: List[float]
    W: List[List[float]]
    b: List[float]
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class WeakLabelConfig:
    free_delta_x_max: float = 0.15
    contact_delta_x_min: float = 0.2
    hole_entry_drop_min: float = 0.15
    jam_abs_my_min: float = 2.0
    jam_abs_mz_min: float = 2.0
    jam_window: int = 5
    jam_min_count: int = 3
    release_abs_my_max: float = 1.0
    release_abs_mz_max: float = 1.0
    severity_medium: float = 4.0
    severity_high: float = 7.0


@dataclass
class BuildConfig:
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    weak_label: WeakLabelConfig = field(default_factory=WeakLabelConfig)
    manual_label_filenames: List[str] = field(
        default_factory=lambda: ["labels.json", "labels.csv", "notes.json"]
    )
    save_preview: bool = True
    parquet_fallback: str = "pickle"
