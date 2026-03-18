from __future__ import annotations

from typing import Optional

from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import LinearSVC

from config import ModelConfig


def make_classifier(model_name: str, cfg: ModelConfig):
    name = model_name.lower()
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            class_weight=cfg.class_weight,
            random_state=cfg.random_state,
            n_jobs=-1,
        )
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=cfg.random_state)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=cfg.random_state)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, class_weight=cfg.class_weight, random_state=cfg.random_state)
    if name == "linear_svc":
        return LinearSVC(class_weight=cfg.class_weight, random_state=cfg.random_state)
    raise ValueError(f"Unsupported classifier model: {model_name}")


def make_regressor(model_name: str, cfg: ModelConfig):
    name = model_name.lower()
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            random_state=cfg.random_state,
            n_jobs=-1,
        )
    if name == "gradient_boosting":
        return GradientBoostingRegressor(random_state=cfg.random_state)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(random_state=cfg.random_state)
    if name == "ridge":
        return Ridge(random_state=cfg.random_state)
    raise ValueError(f"Unsupported regressor model: {model_name}")


def supports_feature_importance(model) -> bool:
    return hasattr(model, "feature_importances_") or hasattr(model, "coef_")
