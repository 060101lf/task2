from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils import maybe_cast_numeric, read_json


@dataclass
class SensorConfig:
    serial_number: Optional[str] = None
    model_name: str = "GF225"
    marker_size: List[int] = field(default_factory=lambda: [9, 9])
    marker_offsets: Optional[List[int]] = None
    output_profile: str = "W240_H240"
    video_profile: str = "MJPG_640_360_30"
    model_path: Optional[str] = None
    enable_marker_tracking: bool = True
    auto_calibrate: bool = False
    auto_background: bool = False


@dataclass
class DisplayConfig:
    enabled: bool = True
    show_depth: bool = True
    show_warped: bool = True
    show_marker: bool = True
    show_overlay: bool = True
    max_side: int = 640


@dataclass
class RecordingConfig:
    fps_hint: int = 30
    save_raw_img: bool = False
    save_marker_image: bool = True
    save_xyz: bool = True
    save_force6d: bool = True
    save_slip: bool = True
    save_preview: bool = True
    image_ext: str = ".png"
    npy_compress: bool = False


@dataclass
class EpisodeMetadata:
    episode_id: str
    L: Optional[float] = None
    r: Optional[float] = None
    theta: Optional[float] = None
    phi: Optional[float] = None
    notes: str = ""
    label_hints: Dict[str, Any] = field(default_factory=dict)
    object_name: str = "screw"
    operator: str = ""


@dataclass
class AppConfig:
    dataset_root: str = "./dataset_root"
    sensor: SensorConfig = field(default_factory=SensorConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    episode: EpisodeMetadata = field(
        default_factory=lambda: EpisodeMetadata(episode_id="episode_0001")
    )


@dataclass
class FeatureListsConfig:
    classifier_features: List[str] = field(
        default_factory=lambda: [
            "delta_x",
            "abs_m_y_canon",
            "abs_m_z_canon",
            "delta_abs_m_y",
            "delta_abs_m_z",
            "delta_delta_x",
            "CoP_x",
            "L",
            "r",
        ]
    )
    classifier_optional_features: List[str] = field(
        default_factory=lambda: ["CoP_y", "Fx", "Fy", "Fz", "Mx", "My", "Mz", "consistency_score"]
    )
    direction_features: List[str] = field(
        default_factory=lambda: ["m_y_canon", "m_z_canon", "CoP_x", "CoP_y", "L", "r"]
    )
    direction_optional_features: List[str] = field(
        default_factory=lambda: ["Fy", "Fz", "consistency_score"]
    )
    step_features: List[str] = field(
        default_factory=lambda: ["abs_m_y_canon", "abs_m_z_canon", "severity", "L", "r", "consistency_score"]
    )
    step_optional_features: List[str] = field(default_factory=lambda: ["delta_x", "CoP_x"])


@dataclass
class LabelConfig:
    phase: str = "phase"
    event: str = "event"
    is_jammed: str = "is_jammed"
    dir_label: str = "dir_label"
    severity: str = "severity"
    episode_id: str = "episode_id"
    frame_id: str = "frame_id"
    target_mu: str = "target_mu"
    target_sigma: str = "target_sigma"
    demo_step: str = "demo_step"


@dataclass
class SplitConfig:
    group_col: str = "episode_id"
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_state: int = 42
    train_groups: List[str] = field(default_factory=list)
    val_groups: List[str] = field(default_factory=list)
    test_groups: List[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    phase_model: str = "random_forest"
    event_model: str = "random_forest"
    direction_model: str = "random_forest"
    step_regressor: str = "hist_gradient_boosting"
    random_state: int = 42
    class_weight: Optional[str] = "balanced"
    n_estimators: int = 300
    max_depth: Optional[int] = None


@dataclass
class StepRuleConfig:
    default_r_max: float = 2.0
    r_max_ratio_to_radius: float = 0.75
    base_mu: float = 0.35
    base_sigma: float = 0.10
    severity_multipliers: Dict[str, float] = field(
        default_factory=lambda: {"low": 1.0, "medium": 1.4, "high": 1.8}
    )
    consistency_default: float = 1.0
    consistency_sigma_gain: float = 0.5
    length_gain: float = 0.02
    clamp_ratio: float = 0.95
    sample_seed: int = 42


@dataclass
class SamplingConfig:
    enabled: bool = True
    balance_phase: bool = True
    balance_event: bool = True
    balance_direction: bool = True
    downsample_free_ratio: float = 0.3
    downsample_surface_contact_ratio: float = 0.5
    min_samples_ratio: float = 0.1
    oversample_jammed_ratio: float = 1.5
    oversample_event_ratio: float = 2.0
    min_consistency_score: float = 0.5
    filter_extreme_values: bool = True
    delta_x_extreme_thresh: float = 2.0
    moment_extreme_thresh: float = 15.0
    preserve_episode_boundary: bool = True
    min_episode_length: int = 30
    save_sampling_report: bool = True


@dataclass
class TrainConfig:
    data_path: str = ""
    output_dir: str = "./outputs"
    features: FeatureListsConfig = field(default_factory=FeatureListsConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    step_rule: StepRuleConfig = field(default_factory=StepRuleConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)


def _parse_simple_yaml_like(path: Path) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    current_section: Optional[str] = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not raw_line.startswith((" ", "\t")) and line.endswith(":"):
            current_section = line[:-1].strip()
            data[current_section] = {}
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        target = data[current_section] if current_section else data
        if value.startswith("[") and value.endswith("]"):
            items = [item.strip() for item in value[1:-1].split(",") if item.strip()]
            target[key] = [maybe_cast_numeric(item) for item in items]
        else:
            target[key] = maybe_cast_numeric(value)
    return data


def _merge_dataclass(instance: Any, overrides: Dict[str, Any]) -> Any:
    for field_name in instance.__dataclass_fields__:
        if field_name not in overrides:
            continue
        current_value = getattr(instance, field_name)
        override_value = overrides[field_name]
        if hasattr(current_value, "__dataclass_fields__") and isinstance(override_value, dict):
            _merge_dataclass(current_value, override_value)
        else:
            setattr(instance, field_name, override_value)
    return instance


def _load_raw_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    return read_json(path) if path.suffix.lower() == ".json" else _parse_simple_yaml_like(path)


def load_config(config_path: Optional[str]) -> AppConfig:
    config = AppConfig()
    raw = _load_raw_config(config_path)
    return _merge_dataclass(config, raw)


def load_training_config(config_path: Optional[str]) -> TrainConfig:
    config = TrainConfig()
    raw = _load_raw_config(config_path)
    return _merge_dataclass(config, raw)
