from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from config import load_training_config
from dataset import drop_empty_string_labels, ensure_episode_column, filter_jammed_with_direction, load_feature_table
from encoders import decode_with_label_encoder, encode_with_label_encoder, fit_label_encoder
from features import augment_feature_table, direction_feature_list
from metrics import evaluate_classification, feature_importance_dict, save_classification_outputs
from models import make_classifier
from pipelines import make_numeric_pipeline, pipeline_supports_scaling
from sample_for_training import DataSampler
from splitters import split_by_episode
from utils import ensure_dir, write_json


def parse_args():
    parser = argparse.ArgumentParser(description="Train task2 jam direction classifier.")
    parser.add_argument("--data", required=True, help="Input frame-level feature table.")
    parser.add_argument("--config", default=None, help="Optional training config.")
    parser.add_argument("--output", default=None, help="Output directory override.")
    parser.add_argument("--no-sampling", action="store_true", help="Disable sampling even if config enables it.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_training_config(args.config)
    cfg.data_path = args.data
    if args.output:
        cfg.output_dir = args.output

    df = load_feature_table(cfg.data_path)
    df = ensure_episode_column(df, cfg.labels)
    df = drop_empty_string_labels(df, [cfg.labels.dir_label])
    df = augment_feature_table(df, cfg.labels)
    jam_df = filter_jammed_with_direction(df, cfg.labels)
    if jam_df.empty:
        raise RuntimeError("No jammed samples with dir_label were found.")

    sampling_report = None
    if cfg.sampling.enabled and not args.no_sampling:
        sampler = DataSampler(jam_df, cfg.labels, cfg.sampling)
        jam_df, sampling_report = sampler.sample()
        if jam_df.empty:
            raise RuntimeError("No jammed samples remaining after sampling.")
        print(f"Sampling applied: {len(jam_df)} jammed samples after sampling")

    feature_names = direction_feature_list(jam_df, cfg.features)
    if not feature_names:
        raise RuntimeError("No usable features were found for direction training.")
    split = split_by_episode(jam_df, cfg.split)
    encoder = fit_label_encoder(split.train_df[cfg.labels.dir_label].astype(str))
    model = make_classifier(cfg.models.direction_model, cfg.models)
    pipeline = make_numeric_pipeline(model, scale=pipeline_supports_scaling(cfg.models.direction_model))
    pipeline.fit(
        split.train_df[feature_names],
        encode_with_label_encoder(split.train_df[cfg.labels.dir_label].astype(str), encoder),
    )

    output_root = ensure_dir(Path(cfg.output_dir))
    output_dir = ensure_dir(output_root / "direction")
    reports_dir = ensure_dir(output_root / "reports")
    configs_dir = ensure_dir(output_root / "configs")
    summary = {
        "feature_names": feature_names,
        "classes": list(encoder.classes_),
        "train_groups": split.train_groups,
        "val_groups": split.val_groups,
        "test_groups": split.test_groups,
        "sampling_applied": sampling_report is not None,
    }
    if sampling_report:
        summary["sampling_report"] = sampling_report
    for split_name, split_df in [("val", split.val_df), ("test", split.test_df)]:
        if split_df.empty:
            continue
        y_true = split_df[cfg.labels.dir_label].astype(str).tolist()
        y_pred = decode_with_label_encoder(pipeline.predict(split_df[feature_names]), encoder)
        metrics = evaluate_classification(y_true, y_pred, labels=list(encoder.classes_))
        summary[split_name] = metrics
        save_classification_outputs(output_dir, f"direction_{split_name}", metrics)

    summary["feature_importance"] = feature_importance_dict(feature_names, pipeline)
    artifact = {
        "pipeline": pipeline,
        "encoder": encoder,
        "feature_names": feature_names,
        "label_column": cfg.labels.dir_label,
    }
    joblib.dump(artifact, output_dir / "direction_artifact.joblib")
    joblib.dump(encoder, output_dir / "direction_encoder.joblib")
    write_json(output_dir / "direction_summary.json", summary)
    write_json(
        configs_dir / "direction_feature_config.json",
        {
            "feature_names": feature_names,
            "direction_model": cfg.models.direction_model,
            "label_column": cfg.labels.dir_label,
        },
    )
    run_summary = {
        "num_samples": int(len(jam_df)),
        "output_dir": str(output_dir),
        "sampling_applied": sampling_report is not None,
    }
    if sampling_report:
        run_summary["sampling_report"] = sampling_report
    write_json(
        reports_dir / "direction_run_summary.json",
        run_summary,
    )
    print(f"Saved direction artifacts to {output_dir}")


if __name__ == "__main__":
    main()
