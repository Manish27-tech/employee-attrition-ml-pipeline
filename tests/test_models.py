"""Candidate models and cross-validation helpers."""

from __future__ import annotations

import pytest

from src.data import split_features_target
from src.models import build_models, cross_validate_models, select_best_model


def test_build_models_returns_four_candidates():
    models = build_models()
    assert set(models) == {
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
    }
    assert all(hasattr(model, "predict_proba") for model in models.values())


def test_models_share_the_same_feature_pipeline():
    models = build_models()
    for model in models.values():
        assert list(model.named_steps) == ["preprocess", "clf"]


def test_cross_validation_reports_expected_metrics(sample_frame):
    train = sample_frame[sample_frame["split"] == "train"].head(320)
    features, target = split_features_target(train)
    scores = cross_validate_models(
        {"logistic_regression": build_models()["logistic_regression"]},
        features,
        target,
        cv_folds=2,
    )
    assert "logistic_regression" in scores
    result = scores["logistic_regression"]
    assert 0 <= result["accuracy"] <= 1
    assert 0 <= result["balanced_accuracy"] <= 1
    assert 0 <= result["macro_f1"] <= 1
    assert 0 <= result["roc_auc"] <= 1
    assert result["fit_seconds"] >= 0


def test_select_best_model_uses_requested_metric():
    scores = {
        "a": {"roc_auc": 0.71, "accuracy": 0.80},
        "b": {"roc_auc": 0.79, "accuracy": 0.74},
    }
    assert select_best_model(scores) == "b"
    assert select_best_model(scores, metric="accuracy") == "a"


def test_select_best_model_rejects_empty_scores():
    with pytest.raises(ValueError, match="no cross-validation"):
        select_best_model({})
