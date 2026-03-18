from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from config import FeatureListsConfig, LabelConfig


SEVERITY_TO_NUMERIC = {"low": 0.0, "medium": 1.0, "high": 2.0}


def _sort_columns(df: pd.DataFrame, labels: LabelConfig) -> pd.DataFrame:
    if "frame_index" in df.columns:
        return df.sort_values([labels.episode_id, "frame_index"]).reset_index(drop=True)
    if labels.frame_id in df.columns:
        return df.sort_values([labels.episode_id, labels.frame_id]).reset_index(drop=True)
    return df.reset_index(drop=True)


def augment_feature_table(df: pd.DataFrame, labels: LabelConfig) -> pd.DataFrame:
    out = df.copy()
    if labels.episode_id not in out.columns:
        out[labels.episode_id] = "episode_0000"
    out = _sort_columns(out, labels)

    if "abs_m_y_canon" not in out.columns and "m_y_canon" in out.columns:
        out["abs_m_y_canon"] = out["m_y_canon"].abs()
    if "abs_m_z_canon" not in out.columns and "m_z_canon" in out.columns:
        out["abs_m_z_canon"] = out["m_z_canon"].abs()
    if "consistency_score" not in out.columns:
        out["consistency_score"] = 1.0

    if "delta_abs_m_y" not in out.columns and "abs_m_y_canon" in out.columns:
        out["delta_abs_m_y"] = (
            out.groupby(labels.episode_id)["abs_m_y_canon"].diff().fillna(0.0)
        )
    if "delta_abs_m_z" not in out.columns and "abs_m_z_canon" in out.columns:
        out["delta_abs_m_z"] = (
            out.groupby(labels.episode_id)["abs_m_z_canon"].diff().fillna(0.0)
        )
    if "delta_delta_x" not in out.columns and "delta_x" in out.columns:
        out["delta_delta_x"] = (
            out.groupby(labels.episode_id)["delta_x"].diff().fillna(0.0)
        )

    if labels.severity in out.columns and "severity_numeric" not in out.columns:
        if pd.api.types.is_numeric_dtype(out[labels.severity]):
            out["severity_numeric"] = out[labels.severity].astype(float)
        else:
            out["severity_numeric"] = (
                out[labels.severity].astype(str).str.lower().map(SEVERITY_TO_NUMERIC).fillna(0.0)
            )
    elif "severity_numeric" not in out.columns:
        out["severity_numeric"] = 0.0

    return out


def select_available_features(df: pd.DataFrame, primary: List[str], optional: List[str]) -> List[str]:
    selected = [column for column in primary if column in df.columns]
    selected.extend([column for column in optional if column in df.columns and column not in selected])
    return selected


def classifier_feature_list(df: pd.DataFrame, cfg: FeatureListsConfig) -> List[str]:
    return select_available_features(df, cfg.classifier_features, cfg.classifier_optional_features)


def direction_feature_list(df: pd.DataFrame, cfg: FeatureListsConfig) -> List[str]:
    return select_available_features(df, cfg.direction_features, cfg.direction_optional_features)


def step_feature_list(df: pd.DataFrame, cfg: FeatureListsConfig) -> List[str]:
    selected: List[str] = []
    for column in cfg.step_features:
        mapped = "severity_numeric" if column == "severity" else column
        if mapped in df.columns and mapped not in selected:
            selected.append(mapped)
    for column in cfg.step_optional_features:
        if column in df.columns and column not in selected:
            selected.append(column)
    return selected
