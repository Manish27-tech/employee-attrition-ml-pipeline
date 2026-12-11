"""Permutation importance, risk bands and profile flags."""

from __future__ import annotations

from src.config import FEATURE_GROUPS
from src.data import split_features_target
from src.explain import (
    permutation_importance_table,
    profile_flags,
    risk_band,
    save_feature_importance,
    save_group_importance,
)


def _risky_profile() -> dict:
    return {
        "overtime": "Yes",
        "job_satisfaction": 1,
        "work_life_balance": 1,
        "distance_from_home": 42,
        "tenure_years": 1.0,
        "num_promotions": 0,
        "stock_options": 0,
        "monthly_income": 3_200,
        "training_hours": 4,
        "remote_ratio": 100,
        "age": 26,
        "department": "Support",
        "job_role": "Coordinator",
        "education": "Bachelor",
    }


def test_risk_band_thresholds():
    assert risk_band(0.0) == "low"
    assert risk_band(0.2499) == "low"
    assert risk_band(0.25) == "moderate"
    assert risk_band(0.4999) == "moderate"
    assert risk_band(0.50) == "high"
    assert risk_band(0.7499) == "high"
    assert risk_band(0.75) == "critical"
    assert risk_band(1.0) == "critical"


def test_risky_profile_raises_all_flags():
    flags = profile_flags(_risky_profile())
    assert len(flags) == 10
    assert "works overtime" in flags
    assert "long commute" in flags
    assert "mostly remote" in flags


def test_healthy_profile_raises_no_flags():
    profile = _risky_profile() | {
        "overtime": "No",
        "job_satisfaction": 4,
        "work_life_balance": 4,
        "distance_from_home": 6,
        "tenure_years": 8,
        "num_promotions": 2,
        "stock_options": 2,
        "monthly_income": 9_500,
        "training_hours": 45,
        "remote_ratio": 20,
    }
    assert profile_flags(profile) == []


def test_permutation_importance_is_ranked(fitted_model, sample_frame):
    test = sample_frame[sample_frame["split"] == "test"]
    features, target = split_features_target(test)
    groups, rows = permutation_importance_table(
        fitted_model, features, target, n_repeats=2, random_state=0
    )
    importances = [row["importance"] for row in rows]
    assert importances == sorted(importances, reverse=True)
    assert len(rows) == len(features.columns)
    assert abs(sum(group["share"] for group in groups) - 1.0) < 0.01
    assert groups == sorted(groups, key=lambda group: group["importance"], reverse=True)


def test_importance_artifacts_are_written(fitted_model, sample_frame, tmp_path):
    test = sample_frame[sample_frame["split"] == "test"]
    features, target = split_features_target(test)
    groups, rows = permutation_importance_table(
        fitted_model, features, target, n_repeats=2, random_state=0
    )
    csv_path = save_feature_importance(rows, tmp_path / "importance.csv")
    png_path = save_group_importance(groups, tmp_path / "groups.png")
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == "feature,group,importance"
    assert png_path.exists() and png_path.stat().st_size > 1_000


def test_importance_rows_use_known_groups(fitted_model, sample_frame):
    test = sample_frame[sample_frame["split"] == "test"]
    features, target = split_features_target(test)
    _, rows = permutation_importance_table(
        fitted_model, features, target, n_repeats=2, random_state=0
    )
    assert {row["group"] for row in rows} <= set(FEATURE_GROUPS)
    assert all(row["importance"] < 1 for row in rows)
