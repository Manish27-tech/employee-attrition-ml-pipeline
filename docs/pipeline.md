# Pipeline notes

## Why this design

The project favours reproducibility over raw score chasing:

1. **Committed synthetic data.** No downloads, no credentials, no drift between CI and
   local runs.
2. **One preprocessing definition.** Both CV and final fitting use the same
   `ColumnTransformer`; there is no leakage from fitting encoders on holdout rows.
3. **Model selection on CV ROC AUC.** Accuracy alone is misleading at a 24.6%
   positive rate. Balanced accuracy and macro F1 are reported alongside it.
4. **Threshold kept explicit.** `DECISION_THRESHOLD` lives in `src/config.py` and is
   echoed in metadata, metrics and the UI.
5. **Explainability at the family level.** One-hot columns are aggregated back to the
   original 14 inputs, then rolled into five families so the output stays readable.

## Stage by stage

### 1. Generate data

`src/generator.py` samples 2,000 employees and assigns labels from a logistic score.
`scripts/build_dataset.py` writes `data/employees.csv` with a `split` column. The
generator is seeded and independent of NumPy's global RNG.

### 2. Validate and split

`src/data.py` checks the schema, target domain, missingness and split values, then
returns train/test frames. `split_features_target` isolates `FEATURE_NAMES`.

### 3. Preprocess

Numeric columns: median imputation then standard scaling.
Categorical columns: most-frequent imputation then one-hot encoding with
`handle_unknown="ignore"`. The trained pipeline owns this transformer, so serving
uses exactly the fitted statistics.

### 4. Compare models

`src/models.py` builds four pipelines and runs `StratifiedKFold(3)` with accuracy,
balanced accuracy, macro F1 and ROC AUC. `select_best_model` picks the highest mean
ROC AUC. All candidate scores are written to `reports/cv_scores.json`.

### 5. Evaluate and explain

The winner is refit on all training rows and scored once on the holdout split.
`src/evaluate.py` produces the metric block and three figures; `src/explain.py` runs
permutation importance on the holdout split and emits feature and group tables.

### 6. Serve

`src/train.py` dumps a single joblib payload containing the fitted pipeline, model
name, threshold, metrics, importances and reference examples. `src/predict.py` wraps
it; `src/api.py` exposes synchronous endpoints; `web/` consumes them with no build
step. The API refuses to start without an artifact and returns a clear message.

## Artifact contents

```text
{
  "model": Pipeline,
  "best_model": "logistic_regression",
  "class_names": {0: "retention", 1: "attrition"},
  "threshold": 0.5,
  "metrics": {...},
  "cv_scores": {...},
  "group_importance": [...],
  "feature_importance": [...],
  "examples": [...],
  "trained_at": "ISO-8601 UTC"
}
```

`artifacts/metadata.json` mirrors the non-model fields for tooling that should not
unpickle a model.

## CI contract

`.github/workflows/ci.yml` runs on every push and pull request:

1. install runtime + dev dependencies;
2. `ruff check src tests scripts`;
3. rebuild the dataset from the generator;
4. `pytest` (64 tests);
5. train with 3-fold CV;
6. `scripts/check_ready.py` verifies the artifact and preprocessing shape.

The workflow has a 20-minute timeout; a full run takes roughly two minutes on a
standard GitHub runner.

## Extension ideas

- Swap the generator for a real CSV behind the same loader.
- Add calibration curves and a threshold sweep report.
- Add SHAP values for local explanations.
- Track experiments with MLflow and promote artifacts by metric.
- Add drift checks on incoming profiles before scoring.
