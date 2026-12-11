"""CSV loading, validation and dataset summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    CLASS_LABELS,
    CLASS_NAMES,
    DATASET_PATH,
    FEATURE_NAMES,
    NUMERIC_FEATURES,
    TARGET,
)


def load_dataset(path: str | Path | None = None) -> dict[str, pd.DataFrame]:
    dataset_path = Path(path or DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Run `python scripts/build_dataset.py`."
        )
    frame = pd.read_csv(dataset_path)
    required = set(FEATURE_NAMES + [TARGET, "split"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"dataset missing columns: {sorted(missing)}")
    if not set(frame["split"].unique()).issubset({"train", "test"}):
        raise ValueError("split column must contain train or test")
    if not set(frame[TARGET].unique()).issubset(set(CLASS_LABELS)):
        raise ValueError("target must be binary 0/1")
    if frame[FEATURE_NAMES].isna().any().any():
        raise ValueError("dataset contains missing feature values")
    if len(frame[frame["split"] == "train"]) == 0 or len(frame[frame["split"] == "test"]) == 0:
        raise ValueError("dataset must contain non-empty train and test splits")
    return {
        "train": frame[frame["split"] == "train"].drop(columns=["split"]).reset_index(drop=True),
        "test": frame[frame["split"] == "test"].drop(columns=["split"]).reset_index(drop=True),
    }


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame[FEATURE_NAMES].copy(), frame[TARGET].astype(int)


def dataset_summary(data: dict[str, pd.DataFrame]) -> dict:
    train = data["train"]
    counts = train[TARGET].value_counts().to_dict()
    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(data["test"])),
        "positive_rate_train": round(float(train[TARGET].mean()), 4),
        "classes": [
            {
                "label": label,
                "name": CLASS_NAMES[label],
                "train_rows": int(counts.get(label, 0)),
                "test_rows": int((data["test"][TARGET] == label).sum()),
            }
            for label in CLASS_LABELS
        ],
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "income_median_train": round(float(train["monthly_income"].median()), 2),
        "tenure_median_train": round(float(train["tenure_years"].median()), 2),
    }
