from __future__ import annotations

import argparse
import __main__
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from config import load_training_config
from dataset import ensure_feature_columns
from features import augment_feature_table
from step_model import DIR_TO_UNIT_VECTOR, RuleBasedStepModel, SemiLearnedStepModel, direction_to_unit_vector

__main__.RuleBasedStepModel = RuleBasedStepModel
__main__.SemiLearnedStepModel = SemiLearnedStepModel


def map_delta_to_deploy_frame(delta_canon: np.ndarray, pose_hint: Optional[Dict[str, Any]] = None) -> np.ndarray:
    if not pose_hint or "phi" not in pose_hint or pose_hint["phi"] is None:
        return delta_canon
    phi = float(pose_hint["phi"])
    if abs(phi) > 2.0 * np.pi:
        phi = np.deg2rad(phi)
    c = np.cos(phi)
    s = np.sin(phi)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return rot @ delta_canon


class Task2InferenceEngine:
    def __init__(self, output_root: str, config_path: Optional[str] = None) -> None:
        self.output_root = Path(output_root)
        self.cfg = load_training_config(config_path)
        self.phase_artifact = self._load_classifier_artifact("phase", self.cfg.labels.phase)
        self.event_artifact = self._load_classifier_artifact("event", self.cfg.labels.event)
        self.direction_artifact = self._try_load(self.output_root / "direction" / "direction_artifact.joblib")
        self.step_model = self._try_load(self.output_root / "step_model" / "step_model.joblib")
        if self.step_model is None:
            self.step_model = RuleBasedStepModel(self.cfg.step_rule)

    def _try_load(self, path: Path):
        return joblib.load(path) if path.exists() else None

    def _load_classifier_artifact(self, canonical_name: str, configured_label: str):
        canonical_path = self.output_root / "classifier" / f"{canonical_name}_artifact.joblib"
        configured_path = self.output_root / "classifier" / f"{configured_label}_artifact.joblib"
        return self._try_load(canonical_path) or self._try_load(configured_path)

    def predict_frame(self, feature_row: Dict[str, Any], pose_hint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        df = augment_feature_table(pd.DataFrame([feature_row]), self.cfg.labels)
        result = {
            "predicted_phase": None,
            "predicted_event": None,
            "predicted_direction": None,
            "mu_r": 0.0,
            "sigma_r": 0.0,
            "r_max": 0.0,
            "sampled_step": 0.0,
            "delta_canon": np.zeros(2, dtype=np.float32),
            "delta_deploy": np.zeros(2, dtype=np.float32),
        }

        if self.phase_artifact is not None:
            phase_df = ensure_feature_columns(df, self.phase_artifact["feature_names"])
            pred = self.phase_artifact["pipeline"].predict(phase_df[self.phase_artifact["feature_names"]])[0]
            result["predicted_phase"] = self.phase_artifact["encoder"].inverse_transform([pred])[0]
        if self.event_artifact is not None:
            event_df = ensure_feature_columns(df, self.event_artifact["feature_names"])
            pred = self.event_artifact["pipeline"].predict(event_df[self.event_artifact["feature_names"]])[0]
            result["predicted_event"] = self.event_artifact["encoder"].inverse_transform([pred])[0]

        if result["predicted_phase"] != "jammed":
            return result

        if self.direction_artifact is not None:
            direction_df = ensure_feature_columns(df, self.direction_artifact["feature_names"])
            pred = self.direction_artifact["pipeline"].predict(direction_df[self.direction_artifact["feature_names"]])[0]
            direction_label = self.direction_artifact["encoder"].inverse_transform([pred])[0]
        else:
            direction_label = "+y"
        result["predicted_direction"] = direction_label

        step_feature_names = getattr(self.step_model, "feature_names", None)
        step_df = ensure_feature_columns(df, step_feature_names) if step_feature_names else df
        step_params = self.step_model.predict_params(step_df).iloc[0].to_dict()
        result.update(step_params)
        unit = direction_to_unit_vector(direction_label)
        delta_canon = float(result["sampled_step"]) * unit
        result["delta_canon"] = delta_canon
        result["delta_deploy"] = map_delta_to_deploy_frame(delta_canon, pose_hint=pose_hint)
        return result


def parse_args():
    parser = argparse.ArgumentParser(description="Run task2 inference on one feature row.")
    parser.add_argument("--outputs", required=True, help="Outputs root produced by training scripts.")
    parser.add_argument("--input-json", required=True, help="Single-row feature json.")
    parser.add_argument("--config", default=None, help="Optional training config.")
    return parser.parse_args()


def main() -> None:
    import json

    args = parse_args()
    engine = Task2InferenceEngine(args.outputs, config_path=args.config)
    feature_row = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    result = engine.predict_frame(feature_row)
    print(result)


if __name__ == "__main__":
    main()
