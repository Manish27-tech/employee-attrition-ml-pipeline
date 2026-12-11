"""Candidate attrition classifiers and stratified cross-validation."""

from __future__ import annotations

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from .config import RANDOM_STATE
from .features import build_pipeline


def build_models(random_state: int = RANDOM_STATE) -> dict:
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(
                C=1.0,
                max_iter=2_000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=320,
                max_depth=14,
                min_samples_leaf=4,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "extra_trees": build_pipeline(
            ExtraTreesClassifier(
                n_estimators=320,
                max_depth=14,
                min_samples_leaf=4,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "gradient_boosting": build_pipeline(
            HistGradientBoostingClassifier(
                max_iter=240,
                learning_rate=0.08,
                max_leaf_nodes=15,
                random_state=random_state,
            )
        ),
    }


def cross_validate_models(models: dict, features, target, cv_folds: int = 3) -> dict:
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
        "roc_auc": "roc_auc",
    }
    results = {}
    for name, model in models.items():
        scores = cross_validate(model, features, target, cv=folds, scoring=scoring, n_jobs=-1)
        results[name] = {
            "accuracy": round(float(scores["test_accuracy"].mean()), 4),
            "balanced_accuracy": round(float(scores["test_balanced_accuracy"].mean()), 4),
            "macro_f1": round(float(scores["test_macro_f1"].mean()), 4),
            "roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
            "roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "fit_seconds": round(float(scores["fit_time"].mean()), 3),
        }
    return results


def select_best_model(scores: dict, metric: str = "roc_auc") -> str:
    if not scores:
        raise ValueError("no cross-validation scores available")
    return max(scores, key=lambda name: scores[name][metric])
