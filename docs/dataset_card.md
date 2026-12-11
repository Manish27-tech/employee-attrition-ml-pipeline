# Dataset card — synthetic employee attrition

## Summary

A deterministic, synthetic tabular dataset of 2,000 employee records for binary
attrition prediction. It is committed to the repository as `data/employees.csv`, so
the project runs offline and every run uses identical rows.

## Generation

`src/generator.py` draws each employee from seeded Python `random` distributions,
computes a logit from 14 features, and samples the label from the resulting Bernoulli
probability. Coefficients encode plausible HR effects:

- overtime increases attrition risk;
- higher job satisfaction and work-life balance reduce it;
- longer tenure, more promotions and stock options reduce it;
- longer commutes and lower income increase it;
- department and role add fixed effects.

A Gaussian noise term (`sd = 0.55`) prevents the label from being a deterministic
function of the inputs, keeping the task non-trivial.

```bash
python scripts/build_dataset.py --train-rows 1600 --test-rows 400 --seed 42
```

Changing the seed changes the rows; the same seed reproduces the committed CSV byte
for byte.

## Splits

| Split | Rows | Retention | Attrition | Attrition rate |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,600 | 1,207 | 393 | 24.56% |
| Test | 400 | 306 | 94 | 23.50% |
| Total | 2,000 | 1,513 | 487 | 24.35% |

Rows are shuffled before the split is assigned. Stratified 3-fold CV is used within
the training split.

## Schema

| Column | Type | Range / categories |
| --- | --- | --- |
| `employee_id` | string | `E00000` … |
| `age` | int | 18–70 |
| `monthly_income` | float | ~2,200–18,000 USD |
| `tenure_years` | float | 0–20 |
| `job_satisfaction` | int | 1–4 |
| `work_life_balance` | int | 1–4 |
| `overtime` | category | Yes, No |
| `distance_from_home` | float | 1–60 km |
| `num_promotions` | int | 0–4 |
| `training_hours` | float | 2–90 |
| `department` | category | Engineering, Sales, Support, Operations, HR |
| `job_role` | category | Analyst, Manager, Engineer, Specialist, Coordinator |
| `education` | category | High School, Bachelor, Master, PhD |
| `stock_options` | int | 0–3 |
| `remote_ratio` | float | 0, 10, 25, 40, 60, 80, 100 |
| `attrition` | int | 0 = retention, 1 = attrition |
| `split` | category | train, test |

## Quality checks

`src/data.py` rejects missing files, missing columns, unknown split values,
non-binary targets, missing feature values and empty splits.
`scripts/check_ready.py` verifies split sizes and preprocessing dimensions.

## Privacy and licensing

No real people are represented. Names, employers and locations are absent by design.
The dataset is released with the repository under the MIT license.

## Known biases

- Distributions are hand-chosen and may not match any real workforce.
- Income and commute ranges are arbitrary.
- No protected attributes, geography, performance history or manager information.
- The generator's additive structure favours linear models.

## Intended uses

Pipeline testing, coursework, demos, benchmarking tabular tooling and interview
exercises. Not suitable for real HR analytics or policy decisions.
