from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd

from config import LabelConfig


def load_feature_table(path: str) -> pd.DataFrame:
    table_path = Path(path).expanduser().resolve()
    suffix = table_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(table_path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(table_path)
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(table_path)
    raise ValueError(f"Unsupported table format: {table_path}")


def drop_empty_string_labels(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = out[column].replace("", pd.NA)
    return out


def ensure_is_jammed(df: pd.DataFrame, labels: LabelConfig) -> pd.DataFrame:
    out = df.copy()
    if labels.is_jammed not in out.columns:
        if labels.phase in out.columns:
            out[labels.is_jammed] = (out[labels.phase].astype(str) == "jammed").astype(int)
        else:
            out[labels.is_jammed] = 0
    return out


def filter_jammed_with_direction(df: pd.DataFrame, labels: LabelConfig) -> pd.DataFrame:
    out = ensure_is_jammed(df, labels)
    if labels.dir_label not in out.columns:
        return out.iloc[0:0].copy()
    mask = out[labels.is_jammed].astype(int) == 1
    mask &= out[labels.dir_label].notna()
    mask &= out[labels.dir_label].astype(str) != ""
    return out.loc[mask].copy()


def optional_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def ensure_episode_column(df: pd.DataFrame, labels: LabelConfig) -> pd.DataFrame:
    out = df.copy()
    if labels.episode_id not in out.columns:
        out[labels.episode_id] = "episode_0000"
    return out


def ensure_feature_columns(df: pd.DataFrame, feature_names: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for column in feature_names:
        if column not in out.columns:
            out[column] = pd.NA
    return out
