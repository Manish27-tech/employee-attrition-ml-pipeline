# Employee Attrition ML Pipeline

[![CI](https://github.com/Manish27-tech/employee-attrition-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Manish27-tech/employee-attrition-ml-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-2f6b4f)
![License](https://img.shields.io/badge/license-MIT-b97a2c)

An end-to-end, offline-reproducible machine learning pipeline that scores employee
attrition risk from HR-style tabular data. It covers deterministic data generation,
preprocessing, four candidate classifiers, stratified cross-validation, holdout
evaluation, permutation importance, a FastAPI service, a browser UI, tests, CI and
Docker packaging.

> **Synthetic benchmark.** The dataset is generated from a known logistic process.
> Metrics validate the pipeline and benchmark, not real-world HR performance. Do not
> use this model to make employment decisions.

## Results

Trained with 3-fold stratified cross-validation on 1,600 employees and evaluated on
400 held-out employees (threshold `0.50`, seed `42`).

| Model | Accuracy | Balanced acc. | Macro F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| **Logistic regression** (selected) | 0.7319 | 0.7313 | 0.6885 | **0.8122** |
| Random forest | **0.7612** | 0.7148 | **0.6991** | 0.7890 |
| Extra trees | 0.7556 | 0.6956 | 0.6861 | 0.7863 |
| Histogram gradient boosting | 0.7556 | 0.6167 | 0.6257 | 0.7578 |

Holdout performance of the selected model:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.7225 |
| Balanced accuracy | 0.7339 |
| Precision (attrition) | 0.4465 |
| Recall (attrition) | 0.7553 |
| Macro F1 | 0.6792 |
| ROC AUC | 0.8024 |
| PR AUC | 0.5563 |
| Log loss | 0.5569 |

Confusion matrix (rows = observed, columns = predicted): `[[218, 88], [23, 71]]`.

The model is deliberately tuned for recall: it catches roughly 76% of employees who
leave, at the cost of false positives. The selected classifier maximises mean CV ROC
AUC rather than raw accuracy.

### What drives the prediction

Global permutation importance on the holdout split, aggregated by feature family:

| Family | Share of positive importance | Features |
| --- | ---: | --- |
| Wellbeing | 74.4% | job satisfaction, overtime, work-life balance |
| Career | 16.5% | tenure, promotions, training, role, department |
| Logistics | 4.8% | distance from home, remote ratio |
| Compensation | 4.2% | monthly income, stock options |
| Background | 0.0% | age, education |

Top individual drivers: `job_satisfaction` (0.0935), `overtime` (0.0873),
`work_life_balance` (0.0666), `department` (0.0175), `distance_from_home` (0.0160).

## Quickstart

```bash
python -m pip install -r requirements.txt
python scripts/build_dataset.py      # writes data/employees.csv (deterministic)
python -m src.train --cv-folds 3     # writes artifacts/ and reports/
python -m pytest                     # 64 tests
python -m uvicorn src.api:app --port 8000
```

Open <http://127.0.0.1:8000> for the browser UI, or
<http://127.0.0.1:8000/docs> for the OpenAPI schema.

### Score a profile from the CLI

```bash
python -m src predict --file examples/risky_employee.json
python -m src info
```

### Call the API

```bash
curl -s http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d @examples/risky_employee.json
```

```json
{
  "label": 1,
  "prediction": "attrition",
  "probability": 0.997,
  "risk_band": "critical",
  "confidence": 0.997,
  "profile_flags": ["works overtime", "low job satisfaction", "..."],
  "top_drivers": [{"feature": "job_satisfaction", "group": "wellbeing", "importance": 0.0935}]
}
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness plus loaded model name |
| `GET` | `/api/classes` | Class labels and decision threshold |
| `GET` | `/api/model` | Metrics, feature/group importance and reference profiles |
| `GET` | `/api/examples` | Held-out reference profiles for the UI |
| `POST` | `/api/predict` | Score one employee profile |
| `POST` | `/api/predict/batch` | Score 1–32 profiles |
| `GET` | `/` | Browser UI |
| `GET` | `/static/*` | UI assets |

Validation is enforced with Pydantic: ranges for numeric fields and fixed categories
for department, role, education and overtime. Unknown categories are rejected rather
than silently coerced.

## Pipeline

```
scripts/build_dataset.py
      │  deterministic logistic model + seeded noise
      ▼
data/employees.csv ──► src/data.py ──► src/features.py
                                         │ median impute + scale
                                         │ one-hot encode
                                         ▼
                              src/models.py (4 candidates)
                                         │ 3-fold stratified CV
                                         ▼
                              select best by ROC AUC
                                         │ refit on all training rows
                                         ▼
                src/evaluate.py ──► reports/metrics.json + figures
                src/explain.py  ──► permutation importance + risk bands
                                         ▼
                artifacts/model.joblib ──► src/predict.py
                                         ▼
                    src/api.py + web/ (FastAPI + browser UI)
```

### Dataset schema

| Column | Type | Description |
| --- | --- | --- |
| `age` | int | Employee age, 18–70 |
| `monthly_income` | float | Monthly gross income in USD |
| `tenure_years` | float | Years at the company |
| `job_satisfaction` | int | 1 (low) to 4 (high) |
| `work_life_balance` | int | 1 (poor) to 4 (excellent) |
| `overtime` | category | `Yes` / `No` |
| `distance_from_home` | float | One-way commute in km |
| `num_promotions` | int | Promotions received |
| `training_hours` | float | Training hours in the last year |
| `department` | category | Engineering, Sales, Support, Operations, HR |
| `job_role` | category | Analyst, Manager, Engineer, Specialist, Coordinator |
| `education` | category | High School, Bachelor, Master, PhD |
| `stock_options` | int | Stock option level, 0–3 |
| `remote_ratio` | float | Remote work percentage, 0–100 |
| `attrition` | int | Target: 1 = left, 0 = stayed |
| `split` | category | `train` or `test` |

The committed CSV contains 1,600 training and 400 test rows (24.6% attrition in
training). Regenerating with the same seed reproduces the file exactly.

## Project layout

```
employee-attrition-ml-pipeline/
├── .github/workflows/ci.yml   # lint, rebuild, test, train, readiness check
├── artifacts/                 # model.joblib + metadata.json (gitignored)
├── data/employees.csv         # committed deterministic dataset
├── docs/                      # model card, dataset card, pipeline notes
├── examples/                  # request payloads for the CLI and API
├── reports/                   # metrics, CV scores, figures (gitignored)
├── scripts/
│   ├── build_dataset.py       # regenerate the CSV
│   ├── check_ready.py         # dataset/preprocessor/artifact smoke check
│   └── predict_example.py     # score a bundled example
├── src/
│   ├── config.py              # paths, features, classes, constants
│   ├── generator.py           # deterministic synthetic HR process
│   ├── data.py                # loading, validation, summaries
│   ├── features.py            # ColumnTransformer pipeline
│   ├── models.py              # candidates + stratified CV
│   ├── evaluate.py            # holdout metrics + figures
│   ├── explain.py             # permutation importance, risk bands, flags
│   ├── train.py               # orchestration and artifact export
│   ├── predict.py             # inference wrapper
│   ├── schemas.py             # Pydantic contracts
│   ├── api.py                 # FastAPI service
│   └── __main__.py            # `python -m src` CLI
├── tests/                     # 64 pytest tests
└── web/                       # browser UI (HTML/CSS/JS, no build step)
```

## Reproducibility

- Python 3.10+; tested on 3.11/3.12.
- `seed_everything(42)` seeds Python and NumPy; the generator has its own seeded RNG.
- 3-fold `StratifiedKFold(shuffle=True, random_state=42)`.
- Deterministic generator means no download step and identical splits everywhere.
- CI rebuilds the dataset from scratch, runs lint and tests, trains, then verifies the
  artifact before passing.

## Testing

```bash
python -m ruff check src tests scripts
python -m pytest
```

The suite covers configuration invariants, generator determinism, CSV validation,
preprocessing edge cases, model selection, metrics, permutation importance, risk
bands, inference contracts, every API route, CLI paths and JSON helpers.

## Docker

```bash
docker build -t employee-attrition-ml .
docker run --rm -p 8000:8000 employee-attrition-ml
```

The image generates the dataset and trains the model during the build, then serves
the API and UI with a health check.

## Limitations and responsible use

- Synthetic relationships are known by construction; near-linear separability is
  expected and does not transfer to real HR data.
- The dataset contains no geography, gender, ethnicity, disability or protected
  attributes, so no fairness claims can be made.
- Permutation importance is global and does not explain an individual prediction.
- Risk bands are heuristics layered on top of the probability, not calibrated
  business thresholds.
- This is a portfolio/reference pipeline, not an HR decision system.

## License

MIT — see [LICENSE](LICENSE).
