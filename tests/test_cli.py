"""CLI smoke tests."""

from __future__ import annotations

import json

from src.__main__ import main


def _profile(model_payload: dict) -> dict:
    profile = model_payload["examples"][0]["profile"]
    return {
        name: (int(value) if hasattr(value, "item") else value)
        for name, value in profile.items()
    }


def test_info_reads_metadata_file(model_path, model_payload, tmp_path, capsys):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"best_model": "logistic_regression"}), encoding="utf-8")
    exit_code = main(
        ["info", "--model", model_path, "--metadata", str(metadata)]
    )
    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["best_model"] == "logistic_regression"


def test_info_falls_back_to_model_artifact(model_path, tmp_path, capsys):
    exit_code = main(
        ["info", "--model", model_path, "--metadata", str(tmp_path / "absent.json")]
    )
    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["best_model"] == "logistic_regression"
    assert "metrics" in output


def test_predict_command_emits_json(model_path, model_payload, capsys):
    exit_code = main(
        [
            "predict",
            "--model",
            model_path,
            "--json",
            json.dumps(_profile(model_payload)),
        ]
    )
    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["prediction"] in {"retention", "attrition"}


def test_predict_command_accepts_file(model_path, model_payload, tmp_path, capsys):
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(_profile(model_payload)), encoding="utf-8")
    exit_code = main(
        ["predict", "--model", model_path, "--file", str(profile_path)]
    )
    assert exit_code == 0
    assert json.loads(capsys.readouterr().out)["label"] in {0, 1}
