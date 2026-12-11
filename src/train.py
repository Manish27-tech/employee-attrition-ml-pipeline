"""Train and export the employee-attrition pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import numpy as np

from .config import (
    ARTIFACTS_DIR,
    CLASS_LABELS,
    CLASS_NAMES,
    DECISION_THRESHOLD,
    DEFAULT_CV_FOLDS,
    RANDOM_STATE,
    REPORTS_DIR,
)
from .data import dataset_summary, load_dataset, split_features_target
from .evaluate import (
    evaluate_model,
    save_class_metrics,
    save_confusion_matrix,
    save_cv_comparison,
    save_roc_curve,
)
from .explain import (
    permutation_importance_table,
    profile_flags,
    risk_band,
    save_feature_importance,
    save_group_importance,
)
from .features import feature_manifest
from .models import build_models, cross_validate_models, select_best_model
from .utils import save_json, seed_everything, timer


def _examples(features, target, probabilities, threshold) -> list[dict]:
    examples = []
    target = np.asarray(target)
    for label in CLASS_LABELS:
        for index in np.where(target == label)[0][:2]:
            record = features.iloc[index].to_dict()
            probability = float(probabilities[index])
            examples.append(
                {
                    "profile": record,
                    "label": int(label),
                    "verdict": CLASS_NAMES[int(label)],
                    "predicted": int(probability >= threshold),
                    "predicted_verdict": CLASS_NAMES[int(probability >= threshold)],
                    "probability": round(probability, 4),
                    "risk_band": risk_band(probability),
                    "profile_flags": profile_flags(record),
                }
            )
    return examples


def train_pipeline(
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = RANDOM_STATE,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict:
    seed_everything(random_state)
    data = load_dataset()
    summary = dataset_summary(data)
    x_train, y_train = split_features_target(data["train"])
    x_test, y_test = split_features_target(data["test"])

    models = build_models(random_state=random_state)
    with timer("cross-validation"):
        cv_scores = cross_validate_models(models, x_train, y_train, cv_folds=cv_folds)
    best_name = select_best_model(cv_scores)
    best_model = models[best_name]
    with timer("final fit"):
        best_model.fit(x_train, y_train)

    metrics = evaluate_model(best_model, x_test, y_test, DECISION_THRESHOLD)
    probabilities = best_model.predict_proba(x_test)[:, 1]
    with timer("permutation importance"):
        groups, feature_rows = permutation_importance_table(
            best_model, x_test, y_test, random_state=random_state
        )
    examples = _examples(x_test, y_test, probabilities, DECISION_THRESHOLD)
    trained_at = datetime.now(timezone.utc).isoformat()

    artifacts = Path(artifacts_dir)
    reports = Path(reports_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    save_json(cv_scores, reports / "cv_scores.json")
    save_json(metrics, reports / "metrics.json")
    save_json(summary, reports / "dataset_summary.json")
    save_json(feature_manifest(), reports / "feature_manifest.json")
    save_json(groups, reports / "group_importance.json")
    save_json(feature_rows, reports / "feature_importance.json")
    save_confusion_matrix(metrics["confusion_matrix"], reports / "confusion_matrix.png")
    save_class_metrics(metrics["per_class"], reports / "class_metrics.png")
    save_cv_comparison(cv_scores, reports / "cv_comparison.png")
    save_roc_curve(best_model, x_test, y_test, reports / "roc_curve.png")
    save_group_importance(groups, reports / "group_importance.png")
    save_feature_importance(feature_rows, reports / "feature_importance.csv")

    metadata = {
        "project": "employee-attrition-ml-pipeline",
        "task": "binary synthetic employee attrition prediction",
        "best_model": best_name,
        "trained_at": trained_at,
        "decision_threshold": DECISION_THRESHOLD,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "dataset": summary,
        "features": feature_manifest(),
        "cv_scores": cv_scores,
        "metrics": metrics,
        "group_importance": groups,
        "feature_importance": feature_rows,
    }
    payload = {
        "model": best_model,
        "best_model": best_name,
        "class_names": CLASS_NAMES,
        "threshold": DECISION_THRESHOLD,
        "metrics": metrics,
        "cv_scores": cv_scores,
        "group_importance": groups,
        "feature_importance": feature_rows,
        "examples": examples,
        "trained_at": trained_at,
    }
    joblib.dump(payload, artifacts / "model.joblib")
    save_json(metadata, artifacts / "metadata.json")

    print(f"best model: {best_name}")
    print(f"holdout accuracy: {metrics['accuracy']:.4f}")
    print(f"holdout balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"holdout macro F1: {metrics['macro_f1']:.4f}")
    print(f"holdout ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"reports: {reports}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the employee attrition pipeline")
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    train_pipeline(cv_folds=args.cv_folds, random_state=args.random_state)


if __name__ == "__main__":
    main()
