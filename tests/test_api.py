"""FastAPI contract tests."""

from __future__ import annotations

import pytest

from src.api import create_app


def _request_profile(model_payload: dict) -> dict:
    profile = model_payload["examples"][0]["profile"]
    return {
        name: (int(value) if hasattr(value, "item") else value)
        for name, value in profile.items()
    }


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "logistic_regression"}


def test_classes_endpoint(client):
    payload = client.get("/api/classes").json()
    assert payload["classes"] == {"0": "retention", "1": "attrition"}
    assert payload["threshold"] == 0.5


def test_model_endpoint_exposes_metrics(client):
    payload = client.get("/api/model").json()
    assert payload["best_model"] == "logistic_regression"
    assert 0.5 < payload["metrics"]["roc_auc"] <= 1
    assert payload["group_importance"]
    assert payload["feature_importance"]


def test_examples_endpoint_returns_reference_profiles(client):
    payload = client.get("/api/examples").json()
    assert len(payload["examples"]) == 2
    assert all("profile" in example for example in payload["examples"])


def test_single_prediction(client, model_payload):
    response = client.post("/api/predict", json=_request_profile(model_payload))
    assert response.status_code == 200
    payload = response.json()
    assert payload["prediction"] in {"retention", "attrition"}
    assert 0 <= payload["probability"] <= 1
    assert len(payload["top_drivers"]) == 5
    assert payload["top_drivers"][0]["feature"]


def test_prediction_rejects_invalid_payload(client, model_payload):
    profile = _request_profile(model_payload)
    profile["job_satisfaction"] = 9
    response = client.post("/api/predict", json=profile)
    assert response.status_code == 422


def test_prediction_rejects_unknown_department(client, model_payload):
    profile = _request_profile(model_payload)
    profile["department"] = "Legal"
    response = client.post("/api/predict", json=profile)
    assert response.status_code == 422


def test_batch_prediction(client, model_payload):
    profile = _request_profile(model_payload)
    response = client.post("/api/predict/batch", json={"employees": [profile, profile]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_batch_rejects_empty_list(client):
    response = client.post("/api/predict/batch", json={"employees": []})
    assert response.status_code == 422


def test_index_serves_the_browser_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "PEOPLE" in response.text and "Employee profile" in response.text


def test_create_app_requires_trained_artifact(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        create_app(tmp_path / "missing.joblib")
