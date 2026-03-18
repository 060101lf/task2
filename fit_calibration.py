from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd

from feature_extractor import extract_episode_features
from schemas import CalibrationParams, FeatureConfig
from utils import ensure_dir, write_json


TARGETS: Dict[str, Tuple[float, float]] = {
    "pure_y_pos": (1.0, 0.0),
    "pure_y_neg": (-1.0, 0.0),
    "pure_z_pos": (0.0, 1.0),
    "pure_z_neg": (0.0, -1.0),
    "mix_ypos_zpos": (1.0, 1.0),
    "mix_ypos_zneg": (1.0, -1.0),
    "mix_yneg_zpos": (-1.0, 1.0),
    "mix_yneg_zneg": (-1.0, -1.0),
}
LEGACY_GROUP_ALIASES: Dict[str, str] = {
    "mixed_pos_pos": "mix_ypos_zpos",
    "mixed_pos_neg": "mix_ypos_zneg",
    "mixed_neg_pos": "mix_yneg_zpos",
    "mixed_neg_neg": "mix_yneg_zneg",
}


def select_stable_frames(
    df: pd.DataFrame,
    window: int = 5,
    middle_ratio: float = 0.6,
    stability_quantile: float = 0.6,
) -> pd.DataFrame:
    if df.empty or len(df) < max(3, window):
        return df

    start = int(len(df) * (1.0 - middle_ratio) / 2.0)
    end = max(start + 1, len(df) - start)
    candidate = df.iloc[start:end].copy()
    if candidate.empty:
        candidate = df.copy()

    score = (
        candidate["delta_x"].diff().abs().fillna(0.0)
        + candidate["m_y_raw"].diff().abs().fillna(0.0)
        + candidate["m_z_raw"].diff().abs().fillna(0.0)
    )
    score = score.rolling(window, min_periods=1).mean().fillna(0.0)
    threshold = float(score.quantile(stability_quantile))
    stable = candidate.loc[score <= threshold].copy()
    return stable if not stable.empty else candidate


def collect_group_features(
    group_dir: Path,
    stable_window: int,
    middle_ratio: float,
    stability_quantile: float,
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    if not group_dir.exists():
        return pd.DataFrame()
    candidate_episodes = [path for path in group_dir.iterdir() if path.is_dir()]
    if not candidate_episodes and (group_dir / "metadata.json").exists():
        candidate_episodes = [group_dir]
    feature_config = FeatureConfig()
    feature_config.transform.use_theta_alignment = False
    feature_config.transform.use_phi_alignment = False
    for episode_dir in sorted(candidate_episodes):
        df = extract_episode_features(episode_dir, feature_config, calib=None)
        if df.empty:
            continue
        frames.append(
            select_stable_frames(
                df,
                window=stable_window,
                middle_ratio=middle_ratio,
                stability_quantile=stability_quantile,
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _find_group_dir(calib_root: Path, group_name: str) -> Path:
    primary = calib_root / group_name
    if primary.exists():
        return primary
    for legacy_name, canonical_name in LEGACY_GROUP_ALIASES.items():
        if canonical_name == group_name and (calib_root / legacy_name).exists():
            return calib_root / legacy_name
    return primary


def fit_calibration(
    calib_root: Path,
    stable_window: int = 5,
    middle_ratio: float = 0.6,
    stability_quantile: float = 0.6,
) -> CalibrationParams:
    free_df = collect_group_features(
        calib_root / "free_space",
        stable_window=stable_window,
        middle_ratio=middle_ratio,
        stability_quantile=stability_quantile,
    )
    if free_df.empty:
        raise RuntimeError("Calibration requires free_space samples.")

    mu0 = free_df[["m_y_raw", "m_z_raw"]].mean().to_numpy(dtype=np.float32)
    sigma0 = free_df[["m_y_raw", "m_z_raw"]].std(ddof=0).replace(0, 1.0).to_numpy(dtype=np.float32)
    sigma0 = np.where(np.abs(sigma0) < 1e-6, 1.0, sigma0)

    x_rows: List[np.ndarray] = []
    y_rows: List[np.ndarray] = []
    used_groups: List[str] = []

    for group_name, target in TARGETS.items():
        df = collect_group_features(
            _find_group_dir(calib_root, group_name),
            stable_window=stable_window,
            middle_ratio=middle_ratio,
            stability_quantile=stability_quantile,
        )
        if df.empty:
            continue
        raw = df[["m_y_raw", "m_z_raw"]].to_numpy(dtype=np.float32)
        normalized = (raw - mu0) / sigma0
        x_rows.append(normalized)
        y_rows.append(np.tile(np.asarray(target, dtype=np.float32), (normalized.shape[0], 1)))
        used_groups.append(group_name)

    if not x_rows:
        warnings.warn(
            "No directional calibration groups were found; falling back to identity calibration.",
            RuntimeWarning,
        )
        W = np.eye(2, dtype=np.float32)
        b = np.zeros(2, dtype=np.float32)
    else:
        X = np.concatenate(x_rows, axis=0)
        Y = np.concatenate(y_rows, axis=0)
        X_aug = np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float32)], axis=1)
        solution, _, _, _ = np.linalg.lstsq(X_aug, Y, rcond=None)
        W = solution[:2, :].T
        b = solution[2, :]

    if len(used_groups) < 2:
        warnings.warn(
            f"Only {len(used_groups)} directional calibration group(s) were used; calibration may be unstable.",
            RuntimeWarning,
        )

    return CalibrationParams(
        mu0=mu0.tolist(),
        sigma0=sigma0.tolist(),
        W=W.tolist(),
        b=np.asarray(b, dtype=np.float32).tolist(),
        metadata={
            "fit_groups": used_groups,
            "stable_window": stable_window,
            "middle_ratio": middle_ratio,
            "stability_quantile": stability_quantile,
            "theta_alignment_used": False,
            "phi_alignment_used": False,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit 2x2 calibration layer.")
    parser.add_argument("--input", required=True, help="Calibration dataset root.")
    parser.add_argument("--output", required=True, help="Output json path.")
    parser.add_argument("--stable-window", type=int, default=5, help="Window for stability filtering.")
    parser.add_argument("--middle-ratio", type=float, default=0.6, help="Keep only the middle ratio of each episode before stability filtering.")
    parser.add_argument("--stability-quantile", type=float, default=0.6, help="Lower quantile keeps more stable frames.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calib = fit_calibration(
        Path(args.input).expanduser().resolve(),
        stable_window=args.stable_window,
        middle_ratio=args.middle_ratio,
        stability_quantile=args.stability_quantile,
    )
    output_path = Path(args.output).expanduser().resolve()
    ensure_dir(output_path.parent)
    write_json(output_path, calib.__dict__)
    print(f"Saved calibration params to {output_path}")


if __name__ == "__main__":
    main()
