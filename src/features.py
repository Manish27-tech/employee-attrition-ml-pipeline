"""Tabular preprocessing for employee attrition."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, FEATURE_NAMES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=True,
    )


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("clf", classifier),
        ]
    )


def base_feature(transformed_name: str) -> str:
    name = transformed_name.split("__", 1)[-1]
    for feature in CATEGORICAL_FEATURES:
        if name == feature or name.startswith(f"{feature}_"):
            return feature
    return name if name in FEATURE_NAMES else name


def feature_manifest() -> dict:
    return {
        "numeric": {
            "features": NUMERIC_FEATURES,
            "impute": "median",
            "scale": "standard",
        },
        "categorical": {
            "features": CATEGORICAL_FEATURES,
            "impute": "most frequent",
            "encode": "one-hot (ignore unknown)",
        },
        "feature_count": len(FEATURE_NAMES),
    }
