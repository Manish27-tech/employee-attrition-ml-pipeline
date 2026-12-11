"""Inference wrapper and artifact loading."""

from __future__ import annotations

import pytest

from src.predict import AttritionPredictor, load_predictor


def _profile(payload: dict) -> dict:
    profile = payload["examples"][0]["profile"]
    return {
        name: (int(value) if hasattr(value, "item") else value)
        for name, value in profile.items()
    }


def test_predict_record_returns_expected_contract(model_payload):
    predictor = AttritionPredictor(model_payload)
    result = predictor.predict_record(_profile(model_payload))
    assert set(result) == {
        "label",
        "prediction",
        "probability",
        "risk_band",
        "confidence",
        "profile_flags",
        "top_drivers",
    }
    assert result["prediction"] in {"retention", "attrition"}
    assert 0 <= result["probability"] <= 1
    assert 0.5 <= result["confidence"] <= 1
    assert result["risk_band"] in {"low", "moderate", "high", "critical"}
    assert len(result["top_drivers"]) == 5


def test_predict_records_handles_batches_and_empty(model_payload):
    predictor = AttritionPredictor(model_payload)
    profile = _profile(model_payload)
    batch = predictor.predict_records([profile, profile, profile])
    assert len(batch) == 3
    assert predictor.predict_records([]) == []


def test_predictor_info_exposes_model_details(model_payload):
    info = AttritionPredictor(model_payload).info()
    assert info["best_model"] == "logistic_regression"
    assert info["threshold"] == 0.5
    assert info["class_names"] == {"0": "retention", "1": "attrition"}
    assert info["metrics"]["roc_auc"] > 0.5
    assert len(info["examples"]) == 2


def test_load_predictor_reads_joblib_artifact(model_path):
    predictor = load_predictor(model_path)
    assert predictor.best_model == "logistic_regression"
    assert predictor.threshold == 0.5


def test_missing_artifact_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run `python -m src.train`"):
        load_predictor(tmp_path / "absent.joblib")
