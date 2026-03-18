from __future__ import annotations

import unittest
from pathlib import Path

import joblib
import pandas as pd

from build_dataset import build_one_episode
from feature_extractor import extract_episode_features
from inference import Task2InferenceEngine
from schemas import BuildConfig, FeatureConfig
from test_helpers import (
    create_episode_dirs,
    make_depth_map,
    make_synthetic_marker_data,
    temp_project_dir,
    write_episode_metadata,
    write_frame,
    write_minimal_calibration_json,
)
from transforms import apply_transform_pipeline, load_calibration, normalize_marker_bundle


class DummyEncoder:
    def inverse_transform(self, values):
        return ["jammed" if int(values[0]) == 1 else "free"]


class DummyPhasePipeline:
    def predict(self, X):
        assert "delta_x" in X.columns
        return [1]


class SmokeTests(unittest.TestCase):
    def test_marker_shape_consistency(self) -> None:
        data = make_synthetic_marker_data(height=3, width=4)
        depth = make_depth_map()
        cfg = FeatureConfig()

        flat_result = apply_transform_pipeline(
            depth_map=depth,
            theta_deg=0.0,
            phi_deg=0.0,
            transform_config=cfg.transform,
            marker_bundle=normalize_marker_bundle(
                marker_origin=data["origin_flat"],
                marker_current=data["current_flat"],
                marker_offset=data["offset_flat"],
            ),
        )

        grid_result = apply_transform_pipeline(
            depth_map=depth,
            theta_deg=0.0,
            phi_deg=0.0,
            transform_config=cfg.transform,
            marker_bundle=normalize_marker_bundle(
                marker_origin=data["origin_grid"],
                marker_current=data["current_grid"],
                marker_offset=data["offset_grid"],
            ),
        )

        print("\n[marker shape consistency]")
        print("flat delta_x:", flat_result["delta_x"])
        print("grid delta_x:", grid_result["delta_x"])
        print("flat m_z_raw:", flat_result["m_z_raw"])
        print("grid m_z_raw:", grid_result["m_z_raw"])
        print("flat marker_contact_count:", flat_result["marker_contact_count"])
        print("grid marker_contact_count:", grid_result["marker_contact_count"])

        self.assertAlmostEqual(flat_result["delta_x"], grid_result["delta_x"], places=6)
        self.assertAlmostEqual(flat_result["m_z_raw"], grid_result["m_z_raw"], places=5)
        self.assertEqual(
            int(flat_result["marker_contact_count"]),
            int(grid_result["marker_contact_count"]),
        )

    def test_fallback_without_marker_offset(self) -> None:
        with temp_project_dir("task2_fallback_") as root:
            episode_dir = root / "raw" / "episode_0001"
            create_episode_dirs(episode_dir)
            write_episode_metadata(episode_dir, episode_id="episode_0001")

            data = make_synthetic_marker_data(height=3, width=4)
            depth = make_depth_map()
            write_frame(
                episode_dir,
                1,
                depth=depth,
                marker_dx=data["marker_dx_grid"],
                marker_dy=data["marker_dy_grid"],
            )

            features = extract_episode_features(episode_dir, FeatureConfig(), calib=None)
            print("\n[fallback without marker_offset]")
            print(features[["frame_index", "delta_x", "m_z_raw", "marker_flat_count"]].to_dict(orient="records"))

            self.assertFalse(features.empty)
            self.assertIn("delta_x", features.columns)
            self.assertIn("m_z_raw", features.columns)
            self.assertTrue(features["delta_x"].notna().all())
            self.assertTrue(features["m_z_raw"].notna().all())

    def test_no_depth_safe_degradation(self) -> None:
        data = make_synthetic_marker_data(height=3, width=4)
        cfg = FeatureConfig()

        result = apply_transform_pipeline(
            depth_map=None,
            theta_deg=0.0,
            phi_deg=0.0,
            transform_config=cfg.transform,
            marker_bundle=normalize_marker_bundle(
                marker_origin=data["origin_grid"],
                marker_current=data["current_grid"],
                marker_offset=data["offset_grid"],
            ),
        )

        print("\n[no depth degradation]")
        print(result)

        self.assertIn("delta_x", result)
        self.assertIn("m_z_raw", result)
        self.assertIn("m_y_raw", result)
        self.assertGreater(result["delta_x"], 0.0)
        self.assertNotEqual(result["m_z_raw"], 0.0)

    def test_build_dataset_minimal_smoke(self) -> None:
        with temp_project_dir("task2_build_") as root:
            raw_root = root / "raw"
            processed_root = root / "processed"
            episode_dir = raw_root / "episode_0001"
            create_episode_dirs(episode_dir)
            write_episode_metadata(episode_dir, episode_id="episode_0001")

            data = make_synthetic_marker_data(height=2, width=3)
            depth = make_depth_map()
            write_frame(
                episode_dir,
                1,
                depth=depth,
                marker_origin=data["origin_grid"],
                marker_current=data["current_grid"],
                marker_offset=data["offset_grid"],
            )
            write_frame(
                episode_dir,
                2,
                depth=depth,
                marker_origin=data["origin_grid"],
                marker_current=data["current_grid"],
                marker_offset=data["offset_grid"] * 1.1,
            )

            calib_json = root / "calib_params.json"
            write_minimal_calibration_json(calib_json)
            calib = load_calibration(str(calib_json))

            features, labels = build_one_episode(
                episode_dir=episode_dir,
                processed_root=processed_root,
                config=BuildConfig(),
                calib=calib,
            )

            print("\n[build_dataset smoke]")
            print("features columns:", sorted(features.columns.tolist())[:20], "...")
            print("labels columns:", labels.columns.tolist())
            print(features[["frame_index", "delta_x", "m_y_canon", "m_z_canon"]].to_dict(orient="records"))
            print(labels[["frame_index", "phase", "event"]].to_dict(orient="records"))

            self.assertFalse(features.empty)
            self.assertFalse(labels.empty)
            for column in ["delta_x", "m_y_canon", "m_z_canon"]:
                self.assertIn(column, features.columns)
            for column in ["phase", "event"]:
                self.assertIn(column, labels.columns)

    def test_inference_missing_features_safe(self) -> None:
        with temp_project_dir("task2_infer_") as root:
            outputs = root / "outputs"
            (outputs / "classifier").mkdir(parents=True, exist_ok=True)

            artifact = {
                "pipeline": DummyPhasePipeline(),
                "encoder": DummyEncoder(),
                "feature_names": ["delta_x", "abs_m_y_canon"],
                "label_column": "phase",
            }
            joblib.dump(artifact, outputs / "classifier" / "phase_artifact.joblib")

            engine = Task2InferenceEngine(str(outputs))
            result = engine.predict_frame({"delta_x": 0.2})
            print("\n[inference missing features]")
            print(result)
            self.assertEqual(result["predicted_phase"], "jammed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
