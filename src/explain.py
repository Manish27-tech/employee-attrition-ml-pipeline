"""Permutation importance, risk bands and employee profile flags."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import FEATURE_GROUPS, FEATURE_NAMES


def permutation_importance_table(
    model,
    features,
    target,
    n_repeats: int = 6,
    random_state: int = 42,
) -> tuple[list[dict], list[dict]]:
    result = permutation_importance(
        model,
        features,
        target,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    group_of = {
        feature: group for group, group_features in FEATURE_GROUPS.items() for feature in group_features
    }
    rows = [
        {
            "feature": feature,
            "group": group_of.get(feature, "other"),
            "importance": round(float(importance), 4),
        }
        for feature, importance in zip(FEATURE_NAMES, result.importances_mean, strict=True)
    ]
    rows.sort(key=lambda row: row["importance"], reverse=True)
    groups: dict[str, float] = {}
    for row in rows:
        groups[row["group"]] = groups.get(row["group"], 0.0) + max(row["importance"], 0.0)
    total = sum(groups.values()) or 1.0
    group_rows = [
        {"group": group, "importance": round(value, 4), "share": round(value / total, 4)}
        for group, value in groups.items()
    ]
    group_rows.sort(key=lambda row: row["importance"], reverse=True)
    return group_rows, rows


def risk_band(probability: float) -> str:
    if probability < 0.25:
        return "low"
    if probability < 0.50:
        return "moderate"
    if probability < 0.75:
        return "high"
    return "critical"


def profile_flags(record: dict) -> list[str]:
    flags = []
    if record["overtime"] == "Yes":
        flags.append("works overtime")
    if record["job_satisfaction"] <= 2:
        flags.append("low job satisfaction")
    if record["work_life_balance"] <= 2:
        flags.append("poor work-life balance")
    if record["distance_from_home"] >= 30:
        flags.append("long commute")
    if record["tenure_years"] <= 2:
        flags.append("short tenure")
    if record["num_promotions"] == 0:
        flags.append("no recent promotion")
    if record["stock_options"] == 0:
        flags.append("no stock options")
    if record["monthly_income"] < 4500:
        flags.append("below-median income")
    if record["training_hours"] < 15:
        flags.append("low training hours")
    if record["remote_ratio"] >= 80:
        flags.append("mostly remote")
    return flags


def save_feature_importance(rows: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def save_group_importance(groups: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = ["#356f5a", "#b67a2c", "#8a5a3b", "#5d6f8a", "#7d6b8f"]
    bars = ax.barh(
        [row["group"].replace("_", " ").title() for row in groups][::-1],
        [row["share"] for row in groups][::-1],
        color=colors[: len(groups)][::-1],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of positive permutation importance")
    ax.set_title("Which feature families drive attrition risk")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
