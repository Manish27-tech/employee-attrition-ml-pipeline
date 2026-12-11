"""Configuration invariants."""

from __future__ import annotations

from src.config import (
    CATEGORICAL_FEATURES,
    CLASS_LABELS,
    CLASS_NAMES,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    NUMERIC_FEATURES,
    TARGET,
)


def test_feature_names_are_unique():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


def test_target_is_not_a_feature():
    assert TARGET not in FEATURE_NAMES
    assert TARGET == "attrition"


def test_feature_groups_cover_every_feature():
    grouped = [name for names in FEATURE_GROUPS.values() for name in names]
    assert set(grouped) == set(FEATURE_NAMES)
    assert len(grouped) == len(set(grouped))


def test_feature_types_partition_the_schema():
    assert set(NUMERIC_FEATURES).isdisjoint(CATEGORICAL_FEATURES)
    assert set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) == set(FEATURE_NAMES)
    assert set(CLASS_NAMES) == set(CLASS_LABELS) == {0, 1}
