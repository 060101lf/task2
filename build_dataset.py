from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd

from feature_extractor import extract_episode_features
from labeling import build_episode_labels
from schemas import BuildConfig, CalibrationParams
from transforms import load_calibration
from utils import ensure_dir, write_json


def save_dataframe(df: pd.DataFrame, base_path: Path, fallback: str = "pickle") -> Path:
    try:
        df.to_parquet(base_path.with_suffix(".parquet"), index=False)
        return base_path.with_suffix(".parquet")
    except Exception:
        if fallback == "pickle":
            target = base_path.with_suffix(".pkl")
            df.to_pickle(target)
            df.to_csv(base_path.with_suffix(".csv"), index=False)
            return target
        target = base_path.with_suffix(".csv")
        df.to_csv(target, index=False)
        return target


def iter_episode_dirs(raw_root: Path) -> Iterable[Path]:
    for path in sorted(raw_root.iterdir()):
        if path.is_dir() and (path / "metadata.json").exists():
            yield path


def build_one_episode(
    episode_dir: Path,
    processed_root: Path,
    config: BuildConfig,
    calib: Optional[CalibrationParams],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    features = extract_episode_features(episode_dir, config.feature, calib=calib)
    labels = build_episode_labels(features, episode_dir, config)

    episode_processed_dir = ensure_dir(processed_root / episode_dir.name)
    feature_file = save_dataframe(features, episode_processed_dir / "features", config.parquet_fallback)
    label_file = save_dataframe(labels, episode_processed_dir / "labels", config.parquet_fallback)
    write_json(
        episode_processed_dir / "manifest.json",
        {
            "episode_name": episode_dir.name,
            "feature_file": str(feature_file),
            "label_file": str(label_file),
            "num_frames": int(len(features)),
        },
    )
    return features, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build processed dataset from raw episodes.")
    parser.add_argument("--input", required=True, help="Raw dataset root.")
    parser.add_argument("--output", required=True, help="Processed dataset root.")
    parser.add_argument("--calib", default=None, help="Calibration params json.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_root = Path(args.input).expanduser().resolve()
    processed_root = ensure_dir(Path(args.output).expanduser().resolve())
    outputs_root = ensure_dir(processed_root.parent / "outputs")
    config = BuildConfig()
    calib = load_calibration(args.calib)

    all_features: List[pd.DataFrame] = []
    all_labels: List[pd.DataFrame] = []
    for episode_dir in iter_episode_dirs(raw_root):
        features, labels = build_one_episode(
            episode_dir=episode_dir,
            processed_root=processed_root,
            config=config,
            calib=calib,
        )
        if not features.empty:
            all_features.append(features)
        if not labels.empty:
            all_labels.append(labels)

    merged_features = pd.concat(all_features, ignore_index=True) if all_features else pd.DataFrame()
    merged_labels = pd.concat(all_labels, ignore_index=True) if all_labels else pd.DataFrame()

    feature_target = save_dataframe(
        merged_features,
        outputs_root / "merged_features",
        config.parquet_fallback,
    )
    label_target = save_dataframe(
        merged_labels,
        outputs_root / "merged_labels",
        config.parquet_fallback,
    )
    write_json(
        outputs_root / "build_manifest.json",
        {
            "num_episodes": sum(1 for _ in iter_episode_dirs(raw_root)),
            "merged_features": str(feature_target),
            "merged_labels": str(label_target),
            "calibration_used": args.calib,
        },
    )
    print(f"Processed {sum(1 for _ in iter_episode_dirs(raw_root))} episodes.")


if __name__ == "__main__":
    main()
