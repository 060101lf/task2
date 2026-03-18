from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import SplitConfig


@dataclass
class SplitResult:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_groups: List[str]
    val_groups: List[str]
    test_groups: List[str]


def _subset_by_groups(df: pd.DataFrame, group_col: str, groups: Iterable[str]) -> pd.DataFrame:
    groups = list(groups)
    if not groups:
        return df.iloc[0:0].copy()
    return df[df[group_col].astype(str).isin([str(group) for group in groups])].copy()


def split_by_episode(df: pd.DataFrame, cfg: SplitConfig) -> SplitResult:
    group_col = cfg.group_col
    groups = df[group_col].astype(str)

    if cfg.train_groups or cfg.val_groups or cfg.test_groups:
        return SplitResult(
            train_df=_subset_by_groups(df, group_col, cfg.train_groups),
            val_df=_subset_by_groups(df, group_col, cfg.val_groups),
            test_df=_subset_by_groups(df, group_col, cfg.test_groups),
            train_groups=[str(x) for x in cfg.train_groups],
            val_groups=[str(x) for x in cfg.val_groups],
            test_groups=[str(x) for x in cfg.test_groups],
        )

    unique_groups = groups.drop_duplicates().to_numpy()
    if len(unique_groups) < 3:
        return SplitResult(
            train_df=df.copy(),
            val_df=df.iloc[0:0].copy(),
            test_df=df.iloc[0:0].copy(),
            train_groups=list(unique_groups.astype(str)),
            val_groups=[],
            test_groups=[],
        )

    gss_outer = GroupShuffleSplit(
        n_splits=1,
        train_size=cfg.train_ratio,
        random_state=cfg.random_state,
    )
    train_idx, temp_idx = next(gss_outer.split(df, groups=groups))
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    if temp_df.empty:
        return SplitResult(train_df, temp_df.copy(), temp_df.copy(), train_df[group_col].astype(str).unique().tolist(), [], [])

    temp_unique_groups = temp_df[group_col].astype(str).drop_duplicates().tolist()
    if len(temp_unique_groups) < 2:
        return SplitResult(
            train_df=train_df,
            val_df=temp_df.copy(),
            test_df=temp_df.iloc[0:0].copy(),
            train_groups=train_df[group_col].astype(str).unique().tolist(),
            val_groups=temp_unique_groups,
            test_groups=[],
        )

    temp_ratio = cfg.val_ratio + cfg.test_ratio
    val_ratio_in_temp = 0.5 if temp_ratio <= 0 else cfg.val_ratio / temp_ratio
    gss_inner = GroupShuffleSplit(
        n_splits=1,
        train_size=val_ratio_in_temp,
        random_state=cfg.random_state,
    )
    val_idx, test_idx = next(gss_inner.split(temp_df, groups=temp_df[group_col].astype(str)))
    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    return SplitResult(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_groups=train_df[group_col].astype(str).unique().tolist(),
        val_groups=val_df[group_col].astype(str).unique().tolist(),
        test_groups=test_df[group_col].astype(str).unique().tolist(),
    )
