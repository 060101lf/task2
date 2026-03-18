from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from scipy.stats import truncnorm

from config import LabelConfig, StepRuleConfig, load_training_config
from dataset import ensure_feature_columns, ensure_is_jammed, load_feature_table
from features import augment_feature_table, step_feature_list
from models import make_regressor
from pipelines import make_numeric_pipeline, pipeline_supports_scaling
from utils import ensure_dir, write_json

sys.modules.setdefault("step_model", sys.modules[__name__])


DIR_TO_UNIT_VECTOR = {
    "+y": np.array([1.0, 0.0], dtype=np.float32),
    "-y": np.array([-1.0, 0.0], dtype=np.float32),
    "+z": np.array([0.0, 1.0], dtype=np.float32),
    "-z": np.array([0.0, -1.0], dtype=np.float32),
    "+y+z": np.array([1.0, 1.0], dtype=np.float32) / np.sqrt(2.0),
    "+y-z": np.array([1.0, -1.0], dtype=np.float32) / np.sqrt(2.0),
    "-y+z": np.array([-1.0, 1.0], dtype=np.float32) / np.sqrt(2.0),
    "-y-z": np.array([-1.0, -1.0], dtype=np.float32) / np.sqrt(2.0),
}


def direction_to_unit_vector(label: str) -> np.ndarray:
    return DIR_TO_UNIT_VECTOR.get(label, np.zeros(2, dtype=np.float32))


def infer_r_max(row: pd.Series, cfg: StepRuleConfig) -> float:
    if "clearance" in row and pd.notna(row["clearance"]):
        return max(float(row["clearance"]), 1e-6)
    if "hole_diameter" in row and "screw_diameter" in row and pd.notna(row["hole_diameter"]) and pd.notna(row["screw_diameter"]):
        clearance = (float(row["hole_diameter"]) - float(row["screw_diameter"])) / 2.0
        if clearance > 0:
            return max(clearance, 1e-6)
        return cfg.default_r_max
    if "r" in row and pd.notna(row["r"]):
        return max(float(row["r"]) * cfg.r_max_ratio_to_radius, 1e-6)
    return cfg.default_r_max


class RuleBasedStepModel:
    def __init__(self, cfg: StepRuleConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.sample_seed)

    def _severity_name(self, row: pd.Series) -> str:
        if "severity" in row and pd.notna(row["severity"]):
            return str(row["severity"]).lower()
        numeric = float(row.get("severity_numeric", 0.0) or 0.0)
        return "high" if numeric >= 2.0 else "medium" if numeric >= 1.0 else "low"

    def predict_params(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for _, row in df.iterrows():
            severity_name = self._severity_name(row)
            severity_scale = self.cfg.severity_multipliers.get(severity_name, 1.0)
            consistency = float(row.get("consistency_score", self.cfg.consistency_default) or self.cfg.consistency_default)
            consistency = min(max(consistency, 0.0), 1.0)
            L = float(row.get("L", 0.0) or 0.0)
            r_max = infer_r_max(row, self.cfg)

            mu_r = self.cfg.base_mu * severity_scale / (1.0 + self.cfg.length_gain * max(L, 0.0))
            mu_r = min(mu_r, r_max * self.cfg.clamp_ratio)
            sigma_r = self.cfg.base_sigma * (1.0 + (1.0 - consistency) * self.cfg.consistency_sigma_gain)
            sigma_r = max(sigma_r, 1e-4)
            sampled_step = self.sample_step(mu_r, sigma_r, r_max)
            rows.append(
                {
                    "mu_r": float(mu_r),
                    "sigma_r": float(sigma_r),
                    "r_max": float(r_max),
                    "sampled_step": float(sampled_step),
                }
            )
        return pd.DataFrame(rows, index=df.index)

    def sample_step(self, mu_r: float, sigma_r: float, r_max: float) -> float:
        a = (0.0 - mu_r) / sigma_r
        b = (r_max - mu_r) / sigma_r
        return float(truncnorm.rvs(a, b, loc=mu_r, scale=sigma_r, random_state=self.rng))


class SemiLearnedStepModel(RuleBasedStepModel):
    def __init__(self, cfg: StepRuleConfig, regressor=None, feature_names=None) -> None:
        super().__init__(cfg)
        self.regressor = regressor
        self.feature_names = feature_names or []
        self.has_learned_mu = False

    def fit(self, df: pd.DataFrame, feature_names, label_column: Optional[str]) -> "SemiLearnedStepModel":
        self.feature_names = list(feature_names)
        if not label_column or label_column not in df.columns:
            return self
        train_df = df[df[label_column].notna()].copy()
        if train_df.empty:
            return self
        X = train_df[self.feature_names]
        y = pd.to_numeric(train_df[label_column], errors="coerce")
        mask = y.notna()
        if mask.sum() == 0:
            return self
        self.regressor.fit(X.loc[mask], y.loc[mask])
        self.has_learned_mu = True
        return self

    def predict_params(self, df: pd.DataFrame) -> pd.DataFrame:
        base = super().predict_params(df)
        if self.has_learned_mu and self.regressor is not None and self.feature_names:
            safe_df = ensure_feature_columns(df, self.feature_names)
            learned_mu = self.regressor.predict(safe_df[self.feature_names])
            base["mu_r"] = np.minimum(learned_mu, base["r_max"] * self.cfg.clamp_ratio)
            base["mu_r"] = np.maximum(base["mu_r"], 0.0)
            base["sampled_step"] = [
                self.sample_step(mu_r, sigma_r, r_max)
                for mu_r, sigma_r, r_max in zip(base["mu_r"], base["sigma_r"], base["r_max"])
            ]
        return base


RuleBasedStepModel.__module__ = "step_model"
SemiLearnedStepModel.__module__ = "step_model"


def build_step_model(df: pd.DataFrame, feature_names, labels: LabelConfig, train_cfg) -> SemiLearnedStepModel:
    if not feature_names:
        raise RuntimeError("No usable features were found for step-model training.")
    estimator = make_regressor(train_cfg.models.step_regressor, train_cfg.models)
    pipeline = make_numeric_pipeline(
        estimator,
        scale=pipeline_supports_scaling(train_cfg.models.step_regressor),
    )
    model = SemiLearnedStepModel(train_cfg.step_rule, pipeline, feature_names)
    label_column = labels.target_mu if labels.target_mu in df.columns else labels.demo_step if labels.demo_step in df.columns else None
    return model.fit(df, feature_names, label_column)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the task2 step model.")
    parser.add_argument("--data", required=True, help="Input frame-level feature table.")
    parser.add_argument("--config", default=None, help="Optional training config.")
    parser.add_argument("--output", default=None, help="Output directory override.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_training_config(args.config)
    if args.output:
        cfg.output_dir = args.output
    if args.data:
        cfg.data_path = args.data

    df = augment_feature_table(load_feature_table(cfg.data_path), cfg.labels)
    df = ensure_is_jammed(df, cfg.labels)
    jam_df = df[df[cfg.labels.is_jammed].astype(int) == 1].copy()
    if jam_df.empty:
        raise RuntimeError("No jammed samples were found for step-model training.")
    feature_names = step_feature_list(jam_df, cfg.features)
    model = build_step_model(jam_df, feature_names, cfg.labels, cfg)

    output_root = ensure_dir(Path(cfg.output_dir))
    output_dir = ensure_dir(output_root / "step_model")
    reports_dir = ensure_dir(output_root / "reports")
    configs_dir = ensure_dir(output_root / "configs")
    joblib.dump(model, output_dir / "step_model.joblib")
    write_json(
        output_dir / "step_model_config.json",
        {
            "feature_names": feature_names,
            "has_learned_mu": model.has_learned_mu,
            "rule_config": cfg.step_rule,
        },
    )
    write_json(
        configs_dir / "step_model_feature_config.json",
        {
            "feature_names": feature_names,
            "step_regressor": cfg.models.step_regressor,
            "has_learned_mu": model.has_learned_mu,
        },
    )
    write_json(
        reports_dir / "step_model_run_summary.json",
        {
            "num_jammed_samples": int(len(jam_df)),
            "has_learned_mu": model.has_learned_mu,
            "output_dir": str(output_dir),
        },
    )
    print(f"Saved step model to {output_dir}")


if __name__ == "__main__":
    main()
