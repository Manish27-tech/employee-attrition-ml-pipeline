"""Holdout metrics and report figures."""

from __future__ import annotations

import json

from src.data import split_features_target
from src.evaluate import (
    evaluate_model,
    save_class_metrics,
    save_confusion_matrix,
    save_cv_comparison,
    save_roc_curve,
)


def _holdout(model, sample_frame):
    test = sample_frame[sample_frame["split"] == "test"]
    return model, *split_features_target(test)


def test_evaluate_model_returns_calibrated_block(fitted_model, sample_frame):
    model, features, target = _holdout(fitted_model, sample_frame)
    metrics = evaluate_model(model, features, target)
    assert set(metrics) >= {
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "macro_f1",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "confusion_matrix",
        "per_class",
    }
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["log_loss"] <= 2
    matrix = metrics["confusion_matrix"]
    assert len(matrix) == 2 and all(len(row) == 2 for row in matrix)
    assert sum(map(sum, matrix)) == len(target)
    assert len(metrics["per_class"]) == 2


def test_threshold_changes_predicted_support(fitted_model, sample_frame):
    model, features, target = _holdout(fitted_model, sample_frame)
    low = evaluate_model(model, features, target, threshold=0.1)
    high = evaluate_model(model, features, target, threshold=0.9)
    assert low["recall"] >= high["recall"]
    assert low["false_positive_rate"] >= high["false_positive_rate"]


def test_confusion_matrix_figure_is_written(fitted_model, sample_frame, tmp_path):
    model, features, target = _holdout(fitted_model, sample_frame)
    metrics = evaluate_model(model, features, target)
    path = save_confusion_matrix(metrics["confusion_matrix"], tmp_path / "cm.png")
    assert path.exists() and path.stat().st_size > 1_000


def test_class_metric_figure_is_written(fitted_model, sample_frame, tmp_path):
    model, features, target = _holdout(fitted_model, sample_frame)
    metrics = evaluate_model(model, features, target)
    path = save_class_metrics(metrics["per_class"], tmp_path / "classes.png")
    assert path.exists() and path.stat().st_size > 1_000


def test_cv_comparison_figure_is_written(tmp_path):
    scores = {
        "logistic_regression": {"balanced_accuracy": 0.7, "roc_auc": 0.78},
        "random_forest": {"balanced_accuracy": 0.68, "roc_auc": 0.76},
    }
    path = save_cv_comparison(scores, tmp_path / "cv.png")
    assert path.exists() and path.stat().st_size > 1_000


def test_roc_curve_figure_is_written(fitted_model, sample_frame, tmp_path):
    model, features, target = _holdout(fitted_model, sample_frame)
    path = save_roc_curve(model, features, target, tmp_path / "roc.png")
    assert path.exists() and path.stat().st_size > 1_000


def test_metrics_are_json_serialisable(fitted_model, sample_frame):
    model, features, target = _holdout(fitted_model, sample_frame)
    json.dumps(evaluate_model(model, features, target))
