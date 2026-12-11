"""Preprocessing and feature manifest."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, FEATURE_NAMES, NUMERIC_FEATURES
from src.data import split_features_target
from src.features import build_pipeline, build_preprocessor, feature_manifest


def test_preprocessor_encodes_all_features(sample_frame):
    features, _ = split_features_target(sample_frame)
    matrix = build_preprocessor().fit_transform(features)
    assert matrix.shape[0] == len(features)
    assert matrix.shape[1] > len(NUMERIC_FEATURES)
    assert np.isfinite(matrix).all()


def test_preprocessor_ignores_unknown_categories(sample_frame):
    features, _ = split_features_target(sample_frame)
    preprocessor = build_preprocessor().fit(features)
    novel = features.iloc[[0]].copy()
    novel.loc[:, "department"] = "Legal"
    matrix = preprocessor.transform(novel)
    assert matrix.shape == (1, preprocessor.transform(features.iloc[[0]]).shape[1])


def test_pipeline_fits_and_predicts(sample_frame):
    from sklearn.linear_model import LogisticRegression

    features, target = split_features_target(sample_frame)
    pipeline = build_pipeline(LogisticRegression(max_iter=500))
    pipeline.fit(features, target)
    probabilities = pipeline.predict_proba(features.head(5))[:, 1]
    assert probabilities.shape == (5,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_feature_manifest_lists_every_input():
    manifest = feature_manifest()
    assert manifest["feature_count"] == len(FEATURE_NAMES)
    assert manifest["numeric"]["features"] == NUMERIC_FEATURES
    assert manifest["categorical"]["features"] == CATEGORICAL_FEATURES
    assert "ignore unknown" in manifest["categorical"]["encode"]


def test_unknown_numeric_values_are_imputed(sample_frame):
    features, _ = split_features_target(sample_frame)
    preprocessor = build_preprocessor().fit(features)
    with_missing = features.iloc[[0]].copy()
    with_missing.loc[:, "monthly_income"] = np.nan
    matrix = preprocessor.transform(with_missing)
    assert np.isfinite(matrix).all()


def test_categorical_frame_preserves_dtype_contract(sample_frame):
    features, target = split_features_target(sample_frame)
    assert isinstance(features, pd.DataFrame)
    assert isinstance(target, pd.Series)
    assert target.dtype.kind in "iu"
