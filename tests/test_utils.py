"""Shared utility helpers."""

from __future__ import annotations

import json
import random

import numpy as np

from src.utils import load_json, save_json, seed_everything


def test_json_round_trip(tmp_path):
    path = tmp_path / "nested" / "payload.json"
    payload = {"model": "logistic_regression", "roc_auc": 0.8024, "labels": [0, 1]}
    save_json(payload, path)
    assert path.exists()
    assert load_json(path) == payload


def test_json_output_is_indented(tmp_path):
    path = tmp_path / "payload.json"
    save_json({"a": 1, "b": [1, 2]}, path)
    raw = path.read_text(encoding="utf-8")
    assert "\n  " in raw
    assert json.loads(raw) == {"a": 1, "b": [1, 2]}


def test_seed_everything_makes_rngs_reproducible():
    seed_everything(123)
    first = (random.random(), float(np.random.random()))
    seed_everything(123)
    second = (random.random(), float(np.random.random()))
    assert first == second


def test_seed_everything_changes_streams():
    seed_everything(1)
    first = random.random()
    seed_everything(2)
    second = random.random()
    assert first != second
