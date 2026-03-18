from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from schemas import CalibrationParams, FeatureConfig
from transforms import (
    apply_transform_pipeline,
    build_marker_offset_from_components,
    normalize_marker_bundle,
)
from utils import read_json


def _frame_stems(episode_dir: Path) -> List[str]:
    candidates = []
    for subdir, suffix in [("depth", ".npy"), ("warped", ".png"), ("marker_offset", ".npy")]:
        root = episode_dir / subdir
        if root.exists():
            candidates.extend([path.stem for path in root.glob(f"*{suffix}")])
    return sorted(set(candidates))


def _load_optional_npy(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    return np.load(path, allow_pickle=True)


def _load_metadata(episode_dir: Path) -> Dict[str, object]:
    metadata_path = episode_dir / "metadata.json"
    if not metadata_path.exists():
        return {}
    payload = read_json(metadata_path)
    return payload.get("episode", payload)


def _optional_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None


def _parse_frame_index(frame_stem: str) -> int:
    try:
        return int(frame_stem)
    except ValueError:
        digits = "".join(re.findall(r"\d+", frame_stem))
        if digits:
            return int(digits)
        raise ValueError(f"Cannot parse frame index from stem: {frame_stem}")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_marker_bundle(episode_dir: Path, frame_stem: str) -> Dict[str, object]:
    marker_origin = _load_optional_npy(episode_dir / "marker_origin" / f"{frame_stem}.npy")
    marker_current = _load_optional_npy(episode_dir / "marker_current" / f"{frame_stem}.npy")
    marker_offset = _load_optional_npy(episode_dir / "marker_offset" / f"{frame_stem}.npy")

    if marker_offset is None:
        marker_dx = _load_optional_npy(episode_dir / "marker_dx" / f"{frame_stem}.npy")
        marker_dy = _load_optional_npy(episode_dir / "marker_dy" / f"{frame_stem}.npy")
        marker_offset = build_marker_offset_from_components(marker_dx, marker_dy)

    return normalize_marker_bundle(
        marker_origin=marker_origin,
        marker_current=marker_current,
        marker_offset=marker_offset,
    )


def add_dynamic_features(df: pd.DataFrame, window: int) -> pd.DataFrame:
    out = df.copy()
    out["abs_m_y_canon"] = out["m_y_canon"].abs()
    out["abs_m_z_canon"] = out["m_z_canon"].abs()
    out["delta_abs_m_y"] = out["abs_m_y_canon"].diff().fillna(0.0)
    out["delta_abs_m_z"] = out["abs_m_z_canon"].diff().fillna(0.0)
    out["delta_delta_x"] = out["delta_x"].diff().fillna(0.0)
    out["delta_abs_m_y_win"] = (
        out["delta_abs_m_y"].rolling(window, min_periods=1).mean().fillna(0.0)
    )
    out["delta_abs_m_z_win"] = (
        out["delta_abs_m_z"].rolling(window, min_periods=1).mean().fillna(0.0)
    )
    out["delta_delta_x_win"] = (
        out["delta_delta_x"].rolling(window, min_periods=1).mean().fillna(0.0)
    )
    return out


def extract_episode_features(
    episode_dir: Path,
    feature_config: FeatureConfig,
    calib: Optional[CalibrationParams] = None,
) -> pd.DataFrame:
    metadata = _load_metadata(episode_dir)
    theta = _optional_float(metadata.get("theta"))
    phi = _optional_float(metadata.get("phi"))
    L = metadata.get("L")
    r = metadata.get("r")

    rows: List[Dict[str, object]] = []
    for stem in _frame_stems(episode_dir):
        depth_map = _load_optional_npy(episode_dir / "depth" / f"{stem}.npy")
        marker_bundle = load_marker_bundle(episode_dir, stem)

        feature_row = apply_transform_pipeline(
            depth_map=depth_map,
            theta_deg=theta,
            phi_deg=phi,
            transform_config=feature_config.transform,
            calib=calib,
            marker_bundle=marker_bundle,
        )
        feature_row.update(
            {
                "frame_id": stem,
                "frame_index": _parse_frame_index(stem),
                "episode_id": str(metadata.get("episode_id", episode_dir.name)),
                "episode_name": episode_dir.name,
                "theta": theta if theta is not None else np.nan,
                "phi": phi if phi is not None else np.nan,
                "L": float(L) if L is not None else np.nan,
                "r": float(r) if r is not None else np.nan,
                "marker_origin_shape": marker_bundle.get("origin_shape"),
                "marker_current_shape": marker_bundle.get("current_shape"),
                "marker_offset_shape": marker_bundle.get("offset_shape"),
                "marker_flat_count": int(
                    0
                    if marker_bundle.get("flat_offset") is None
                    else len(marker_bundle["flat_offset"])
                ),
            }
        )
        rows.append(feature_row)

    df = pd.DataFrame(rows).sort_values("frame_index").reset_index(drop=True)
    if df.empty:
        return df
    return add_dynamic_features(df, feature_config.dynamic_window)
