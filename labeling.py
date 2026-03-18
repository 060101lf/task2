from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from schemas import BuildConfig
from weak_label_rules import generate_weak_labels


def _load_manual_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _load_manual_json(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "segments" in payload:
        payload = payload["segments"]
    return pd.DataFrame(payload)


def load_manual_labels(episode_dir: Path, config: BuildConfig) -> Optional[pd.DataFrame]:
    for filename in config.manual_label_filenames:
        path = episode_dir / filename
        if not path.exists():
            continue
        if path.suffix.lower() == ".csv":
            df = _load_manual_csv(path)
        elif path.suffix.lower() == ".json":
            df = _load_manual_json(path)
        else:
            continue
        return normalize_manual_labels(df)
    return None


def normalize_manual_labels(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if "frame_index" in out.columns:
        return out
    if "frame_start" in out.columns and "frame_end" in out.columns:
        rows: List[Dict[str, object]] = []
        for _, row in out.iterrows():
            frame_start = int(row["frame_start"])
            frame_end = int(row["frame_end"])
            event = str(row.get("event", "none") or "none")
            is_event_segment = event not in ("", "none")
            for frame_index in range(frame_start, frame_end + 1):
                rows.append(
                    {
                        "frame_index": frame_index,
                        "phase": row.get("phase", ""),
                        "event": event if not is_event_segment else "",
                        "event_interval_start": frame_start if is_event_segment else None,
                        "event_interval_end": frame_end if is_event_segment else None,
                        "event_hint": event if is_event_segment else "",
                        "dir_label": row.get("dir_label", ""),
                        "severity": row.get("severity", ""),
                        "label_source": "manual",
                    }
                )
        return pd.DataFrame(rows)
    return out


def _align_events_from_intervals(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    if labels.empty or "event_interval_start" not in labels.columns:
        return labels

    out = labels.copy()
    out["event"] = out.get("event", "").replace({None: "", pd.NA: ""}).fillna("")

    interval_rows = out.dropna(subset=["event_interval_start", "event_interval_end"])
    interval_rows = interval_rows[interval_rows["event_hint"].astype(str) != ""]
    for _, row in (
        interval_rows[["event_interval_start", "event_interval_end", "event_hint"]]
        .drop_duplicates()
        .iterrows()
    ):
        start = int(row["event_interval_start"])
        end = int(row["event_interval_end"])
        hint = str(row["event_hint"])
        window = features[(features["frame_index"] >= start) & (features["frame_index"] <= end)].copy()
        if window.empty:
            continue

        if hint == "hole_entry":
            score = -window["delta_delta_x_win"].fillna(0.0)
        elif hint == "jam_onset":
            score = window[["delta_abs_m_y_win", "delta_abs_m_z_win"]].abs().max(axis=1).fillna(0.0)
        elif hint == "jam_release":
            score = -(window["abs_m_y_canon"] + window["abs_m_z_canon"]).fillna(0.0)
        else:
            continue

        if score.empty or score.isna().all():
            continue
        precise_frame = int(window.loc[score.idxmax(), "frame_index"])
        out.loc[(out["frame_index"] >= start) & (out["frame_index"] <= end), "event"] = ""
        out.loc[out["frame_index"] == precise_frame, "event"] = hint

    return out.drop(columns=["event_interval_start", "event_interval_end", "event_hint"], errors="ignore")


def merge_labels(features: pd.DataFrame, weak_labels: pd.DataFrame, manual_labels: Optional[pd.DataFrame]) -> pd.DataFrame:
    labels = weak_labels.copy()
    if manual_labels is not None and not manual_labels.empty:
        manual = _align_events_from_intervals(features, manual_labels.copy())
        if "episode_id" not in manual.columns:
            manual["episode_id"] = features["episode_id"].iloc[0]
        labels = labels.set_index("frame_index")
        manual = manual.set_index("frame_index")
        for column in ["phase", "event", "dir_label", "severity", "label_source"]:
            if column not in manual.columns:
                continue
            labels.loc[manual.index, column] = manual[column]
        labels = labels.reset_index()
    return labels.sort_values("frame_index").reset_index(drop=True)


def build_episode_labels(features: pd.DataFrame, episode_dir: Path, config: BuildConfig) -> pd.DataFrame:
    weak = generate_weak_labels(features, config.weak_label)
    manual = load_manual_labels(episode_dir, config)
    return merge_labels(features, weak, manual)
