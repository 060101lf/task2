from __future__ import annotations

import numpy as np
import pandas as pd

from schemas import WeakLabelConfig


def infer_dir_label(my_value: float, mz_value: float) -> str:
    if abs(my_value) >= abs(mz_value):
        return "+y" if my_value >= 0 else "-y"
    return "+z" if mz_value >= 0 else "-z"


def infer_severity(my_value: float, mz_value: float, config: WeakLabelConfig) -> str:
    score = max(abs(my_value), abs(mz_value))
    if score >= config.severity_high:
        return "high"
    if score >= config.severity_medium:
        return "medium"
    return "low"


def generate_weak_labels(features: pd.DataFrame, config: WeakLabelConfig) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame()

    df = features.copy().reset_index(drop=True)
    abs_my = df["m_y_canon"].abs()
    abs_mz = df["m_z_canon"].abs()
    delta_x = df["delta_x"]
    delta_drop = -df["delta_delta_x_win"].fillna(0.0)

    jam_score = ((abs_my >= config.jam_abs_my_min) | (abs_mz >= config.jam_abs_mz_min)).astype(int)
    jam_window_hits = jam_score.rolling(config.jam_window, min_periods=1).sum()
    is_jammed = jam_window_hits >= config.jam_min_count

    is_free = (delta_x.abs() <= config.free_delta_x_max) & (abs_my <= config.release_abs_my_max) & (
        abs_mz <= config.release_abs_mz_max
    )
    is_contact = delta_x.abs() >= config.contact_delta_x_min

    phase = np.full(len(df), "surface_contact", dtype=object)
    phase[is_free.to_numpy()] = "free"

    hole_entry = (
        (delta_drop >= config.hole_entry_drop_min)
        & (~is_jammed)
        & is_contact
        & (phase != "free")
    )

    entered = False
    for idx in range(len(df)):
        if is_jammed.iloc[idx]:
            phase[idx] = "jammed"
            continue
        if hole_entry.iloc[idx]:
            entered = True
        if entered and not is_free.iloc[idx]:
            phase[idx] = "inserting"
        elif not is_free.iloc[idx]:
            phase[idx] = "surface_contact"
        if is_free.iloc[idx]:
            entered = False

    event = np.full(len(df), "none", dtype=object)
    prev_jammed = False
    for idx in range(len(df)):
        if hole_entry.iloc[idx]:
            event[idx] = "hole_entry"
        if is_jammed.iloc[idx] and not prev_jammed:
            event[idx] = "jam_onset"
        if prev_jammed and not is_jammed.iloc[idx] and phase[idx] == "inserting":
            event[idx] = "jam_release"
        prev_jammed = bool(is_jammed.iloc[idx])

    dir_label = np.array(["" for _ in range(len(df))], dtype=object)
    severity = np.array(["" for _ in range(len(df))], dtype=object)
    for idx in range(len(df)):
        if phase[idx] != "jammed":
            continue
        dir_label[idx] = infer_dir_label(df.loc[idx, "m_y_canon"], df.loc[idx, "m_z_canon"])
        severity[idx] = infer_severity(df.loc[idx, "m_y_canon"], df.loc[idx, "m_z_canon"], config)

    return pd.DataFrame(
        {
            "frame_index": df["frame_index"],
            "episode_id": df["episode_id"],
            "phase": phase,
            "event": event,
            "dir_label": dir_label,
            "severity": severity,
            "label_source": "weak_rule",
        }
    )
