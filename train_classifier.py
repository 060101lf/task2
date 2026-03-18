from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from config import load_training_config
from dataset import drop_empty_string_labels, ensure_episode_column, load_feature_table
from encoders import decode_with_label_encoder, encode_with_label_encoder, fit_label_encoder
from features import augment_feature_table, classifier_feature_list
from metrics import evaluate_classification, feature_importance_dict, save_classification_outputs
from models import make_classifier
from pipelines import make_numeric_pipeline, pipeline_supports_scaling
from splitters import split_by_episode
from utils import ensure_dir, write_json


def parse_args():
    parser = argparse.ArgumentParser(description="Train task2 phase/event classifiers.")
    parser.add_argument("--data", required=True, help="Input frame-level feature table.")
    parser.add_argument("--config", default=None, help="Optional training config path.")
    parser.add_argument("--output", default=None, help="Output directory override.")
    return parser.parse_args()


def train_one_label(df, label_column, feature_names, model_name, cfg, output_dir: Path):
    usable = df[df[label_column].notna()].copy()
    if usable.empty:
        return None
    if not feature_names:
        raise RuntimeError(f"No usable features were found for {label_column}.")

    split = split_by_episode(usable, cfg.split)
    if split.train_df.empty:
        raise RuntimeError(f"Training split for {label_column} is empty.")
    encoder = fit_label_encoder(split.train_df[label_column].astype(str))
    model = make_classifier(model_name, cfg.models)
    pipeline = make_numeric_pipeline(model, scale=pipeline_supports_scaling(model_name))
    pipeline.fit(split.train_df[feature_names], encode_with_label_encoder(split.train_df[label_column].astype(str), encoder))

    metrics_bundle = {
        "feature_names": feature_names,
        "train_groups": split.train_groups,
        "val_groups": split.val_groups,
        "test_groups": split.test_groups,
    }
    for split_name, split_df in [("val", split.val_df), ("test", split.test_df)]:
        if split_df.empty:
            continue
        y_true = split_df[label_column].astype(str).tolist()
        y_pred = decode_with_label_encoder(pipeline.predict(split_df[feature_names]), encoder)
        metrics = evaluate_classification(y_true, y_pred, labels=list(encoder.classes_))
        metrics_bundle[split_name] = metrics
        save_classification_outputs(output_dir, f"{label_column}_{split_name}", metrics)

    metrics_bundle["classes"] = list(encoder.classes_)
    metrics_bundle["feature_importance"] = feature_importance_dict(feature_names, pipeline)
    artifact = {
        "pipeline": pipeline,
        "encoder": encoder,
        "feature_names": feature_names,
        "label_column": label_column,
    }
    joblib.dump(artifact, output_dir / f"{label_column}_artifact.joblib")
    if label_column == cfg.labels.phase:
        joblib.dump(artifact, output_dir / "phase_artifact.joblib")
    if label_column == cfg.labels.event:
        joblib.dump(artifact, output_dir / "event_artifact.joblib")
    write_json(output_dir / f"{label_column}_summary.json", metrics_bundle)
    return artifact


def main() -> None:
    args = parse_args()
    cfg = load_training_config(args.config)
    cfg.data_path = args.data
    if args.output:
        cfg.output_dir = args.output

    df = load_feature_table(cfg.data_path)
    df = ensure_episode_column(df, cfg.labels)
    df = drop_empty_string_labels(df, [cfg.labels.phase, cfg.labels.event])
    df = augment_feature_table(df, cfg.labels)
    feature_names = classifier_feature_list(df, cfg.features)

    output_root = ensure_dir(Path(cfg.output_dir))
    output_dir = ensure_dir(output_root / "classifier")
    reports_dir = ensure_dir(output_root / "reports")
    configs_dir = ensure_dir(output_root / "configs")
    phase_artifact = None
    event_artifact = None
    if cfg.labels.phase in df.columns:
        phase_artifact = train_one_label(df, cfg.labels.phase, feature_names, cfg.models.phase_model, cfg, output_dir)
    if cfg.labels.event in df.columns:
        event_artifact = train_one_label(df, cfg.labels.event, feature_names, cfg.models.event_model, cfg, output_dir)

    if phase_artifact is not None:
        joblib.dump(phase_artifact["encoder"], output_dir / f"{cfg.labels.phase}_encoder.joblib")
    if event_artifact is not None:
        joblib.dump(event_artifact["encoder"], output_dir / f"{cfg.labels.event}_encoder.joblib")

    write_json(
        output_dir / "feature_config.json",
        {
            "feature_names": feature_names,
            "phase_trained": phase_artifact is not None,
            "event_trained": event_artifact is not None,
        },
    )
    write_json(
        configs_dir / "classifier_feature_config.json",
        {
            "feature_names": feature_names,
            "phase_model": cfg.models.phase_model,
            "event_model": cfg.models.event_model,
            "labels": {"phase": cfg.labels.phase, "event": cfg.labels.event},
        },
    )
    write_json(
        reports_dir / "classifier_run_summary.json",
        {
            "phase_trained": phase_artifact is not None,
            "event_trained": event_artifact is not None,
            "output_dir": str(output_dir),
        },
    )
    print(f"Saved classifier artifacts to {output_dir}")


if __name__ == "__main__":
    main()
