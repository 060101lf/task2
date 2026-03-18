from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from utils import ensure_dir, write_json


def evaluate_classification(y_true, y_pred, labels: List[str]) -> Dict[str, object]:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class_accuracy = {}
    for index, label in enumerate(labels):
        row_sum = cm[index].sum()
        per_class_accuracy[label] = float(cm[index, index] / row_sum) if row_sum > 0 else 0.0
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "classification_report": report,
        "per_class_accuracy": per_class_accuracy,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
    }


def save_classification_outputs(output_dir: Path, name: str, metrics: Dict[str, object]) -> None:
    ensure_dir(output_dir)
    write_json(output_dir / f"{name}_metrics.json", metrics)
    labels = metrics["labels"]
    cm = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
    cm.to_csv(output_dir / f"{name}_confusion_matrix.csv", index=True)


def feature_importance_dict(feature_names: List[str], pipeline) -> Dict[str, float]:
    estimator = pipeline.named_steps["estimator"]
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        coef = estimator.coef_
        importances = abs(coef).mean(axis=0) if getattr(coef, "ndim", 1) > 1 else abs(coef)
    else:
        return {}
    return {feature: float(value) for feature, value in zip(feature_names, importances)}
