from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import LabelConfig, SamplingConfig, load_training_config
from dataset import load_feature_table


class DataSampler:
    def __init__(self, df: pd.DataFrame, labels: LabelConfig, config: SamplingConfig):
        self.df = df.copy()
        self.labels = labels
        self.config = config
        self.original_stats: Dict = {}
        self.final_stats: Dict = {}
        self.removed_stats: Dict = {
            "consistency_filtered": 0,
            "extreme_delta_x_filtered": 0,
            "extreme_moment_filtered": 0,
            "short_episode_filtered": 0,
        }

    def sample(self) -> Tuple[pd.DataFrame, Dict]:
        if not self.config.enabled:
            return self.df, {"status": "sampling_disabled", "original_samples": len(self.df)}

        self.original_stats = self._compute_stats()

        self._apply_quality_filter()
        self._apply_stratified_sampling()
        self._apply_oversampling()

        self.final_stats = self._compute_stats()

        report = {
            "original_samples": self.original_stats.get("total", 0),
            "final_samples": self.final_stats.get("total", 0),
            "removed_by_filter": self.removed_stats,
            "phase_distribution": {
                "before": self.original_stats.get("phase", {}),
                "after": self.final_stats.get("phase", {}),
            },
            "event_distribution": {
                "before": self.original_stats.get("event", {}),
                "after": self.final_stats.get("event", {}),
            },
            "episodes_before": self.original_stats.get("episodes", 0),
            "episodes_after": self.final_stats.get("episodes", 0),
        }
        return self.df, report

    def _compute_stats(self) -> Dict:
        stats: Dict = {"total": len(self.df)}
        if self.labels.phase in self.df.columns:
            stats["phase"] = self.df[self.labels.phase].value_counts().to_dict()
        if self.labels.event in self.df.columns:
            stats["event"] = self.df[self.labels.event].value_counts().to_dict()
        if self.labels.dir_label in self.df.columns and self.labels.phase in self.df.columns:
            jam_df = self.df[self.df[self.labels.phase] == "jammed"]
            stats["direction"] = jam_df[self.labels.dir_label].value_counts().to_dict()
        if self.labels.episode_id in self.df.columns:
            stats["episodes"] = len(self.df[self.labels.episode_id].unique())
        return stats

    def _apply_quality_filter(self):
        mask = pd.Series([True] * len(self.df), index=self.df.index)

        if self.config.filter_extreme_values:
            if "delta_x" in self.df.columns:
                delta_mask = self.df["delta_x"].abs() <= self.config.delta_x_extreme_thresh
                self.removed_stats["extreme_delta_x_filtered"] = (~delta_mask).sum()
                mask &= delta_mask

            for col in ["m_y_canon", "m_z_canon"]:
                if col in self.df.columns:
                    moment_mask = self.df[col].abs() <= self.config.moment_extreme_thresh
                    self.removed_stats["extreme_moment_filtered"] += (~moment_mask).sum()
                    mask &= moment_mask

        if self.config.min_consistency_score > 0 and "consistency_score" in self.df.columns:
            consistency_mask = self.df["consistency_score"].fillna(1.0) >= self.config.min_consistency_score
            self.removed_stats["consistency_filtered"] = (~consistency_mask).sum()
            mask &= consistency_mask

        self.df = self.df[mask].copy()

    def _apply_stratified_sampling(self):
        if self.labels.episode_id not in self.df.columns:
            return

        sampled_dfs: List[pd.DataFrame] = []

        for episode_id in self.df[self.labels.episode_id].unique():
            episode_df = self.df[self.df[self.labels.episode_id] == episode_id].copy()

            if len(episode_df) < self.config.min_episode_length:
                self.removed_stats["short_episode_filtered"] += len(episode_df)
                continue

            sampled_episode = self._sample_episode(episode_df)
            sampled_dfs.append(sampled_episode)

        self.df = pd.concat(sampled_dfs, ignore_index=True) if sampled_dfs else pd.DataFrame()

    def _sample_episode(self, episode_df: pd.DataFrame) -> pd.DataFrame:
        result_dfs: List[pd.DataFrame] = []

        if self.labels.event in episode_df.columns and self.config.balance_event:
            for event_type in ["hole_entry", "jam_onset", "jam_release"]:
                event_samples = episode_df[episode_df[self.labels.event] == event_type]
                if len(event_samples) > 0:
                    result_dfs.append(event_samples)

        if self.labels.phase in episode_df.columns:
            jam_samples = episode_df[episode_df[self.labels.phase] == "jammed"]
            if len(jam_samples) > 0:
                result_dfs.append(jam_samples)

            if self.config.balance_phase:
                free_samples = episode_df[episode_df[self.labels.phase] == "free"]
                if len(free_samples) > 0:
                    n_keep = max(
                        int(len(free_samples) * self.config.downsample_free_ratio),
                        int(len(episode_df) * self.config.min_samples_ratio),
                    )
                    result_dfs.append(free_samples.sample(n=min(n_keep, len(free_samples)), random_state=42))

                sc_samples = episode_df[episode_df[self.labels.phase] == "surface_contact"]
                if len(sc_samples) > 0:
                    n_keep = max(
                        int(len(sc_samples) * self.config.downsample_surface_contact_ratio),
                        int(len(episode_df) * self.config.min_samples_ratio),
                    )
                    result_dfs.append(sc_samples.sample(n=min(n_keep, len(sc_samples)), random_state=42))

                inserting_samples = episode_df[episode_df[self.labels.phase] == "inserting"]
                if len(inserting_samples) > 0:
                    result_dfs.append(inserting_samples)

        return pd.concat(result_dfs, ignore_index=True) if result_dfs else episode_df

    def _apply_oversampling(self):
        if not self.config.balance_event:
            return

        if self.labels.event not in self.df.columns:
            return

        oversampled_dfs = [self.df]

        for event_type in ["hole_entry", "jam_onset", "jam_release"]:
            event_samples = self.df[self.df[self.labels.event] == event_type]
            if len(event_samples) == 0:
                continue

            n_target = int(len(event_samples) * (self.config.oversample_event_ratio - 1))
            if n_target <= 0:
                continue

            augmented = self._interpolate_augment(event_samples, n_target)
            if augmented is not None and not augmented.empty:
                oversampled_dfs.append(augmented)

        self.df = pd.concat(oversampled_dfs, ignore_index=True)

    def _interpolate_augment(self, samples: pd.DataFrame, n_augment: int) -> Optional[pd.DataFrame]:
        if len(samples) < 2:
            return None

        feature_cols = ["delta_x", "m_y_canon", "m_z_canon", "CoP_x", "delta_abs_m_y", "delta_abs_m_z"]
        feature_cols = [c for c in feature_cols if c in samples.columns]

        if len(feature_cols) == 0:
            return None

        augmented_rows: List[Dict] = []
        sample_indices = samples.index.tolist()

        for _ in range(n_augment):
            idx1, idx2 = np.random.choice(sample_indices, 2, replace=False)
            if abs(idx1 - idx2) < 2:
                continue

            row1 = samples.loc[idx1]
            row2 = samples.loc[idx2]

            alpha = np.random.uniform(0.2, 0.8)
            new_row = {}
            for col in feature_cols:
                v1 = pd.to_numeric(row1[col], errors="coerce")
                v2 = pd.to_numeric(row2[col], errors="coerce")
                if pd.notna(v1) and pd.notna(v2):
                    new_row[col] = float(v1 * alpha + v2 * (1 - alpha))

            if new_row:
                base_row = row1.to_dict()
                base_row.update(new_row)
                augmented_rows.append(base_row)

        return pd.DataFrame(augmented_rows) if augmented_rows else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample training data before training")
    parser.add_argument("--input", required=True, help="Input feature table (merged_features.csv/parquet)")
    parser.add_argument("--output", required=True, help="Output sampled feature table")
    parser.add_argument("--config", default=None, help="Optional training config yaml/json")
    parser.add_argument("--report", default=None, help="Optional sampling report output path")
    parser.add_argument("--no-sampling", action="store_true", help="Disable sampling even if config enables it")
    return parser.parse_args()


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix in {".parquet", ".pq"}:
        df.to_parquet(path, index=False)
    else:
        df.to_parquet(path.with_suffix(".parquet"), index=False)


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    df = load_feature_table(str(input_path))

    labels = LabelConfig()

    if args.config:
        cfg = load_training_config(args.config)
        sampling_config = cfg.sampling
    else:
        sampling_config = SamplingConfig()

    if args.no_sampling:
        sampling_config.enabled = False

    sampler = DataSampler(df, labels, sampling_config)
    sampled_df, report = sampler.sample()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_dataframe(sampled_df, output_path)

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

    print(f"Sampling completed:")
    print(f"  Original samples: {report.get('original_samples', len(df))}")
    print(f"  Final samples: {report.get('final_samples', len(sampled_df))}")
    print(f"  Output saved to: {output_path}")

    if "phase_distribution" in report:
        print("\nPhase distribution:")
        for phase, count in report["phase_distribution"]["after"].items():
            before = report["phase_distribution"]["before"].get(phase, 0)
            print(f"  {phase}: {before} -> {count}")


if __name__ == "__main__":
    main()