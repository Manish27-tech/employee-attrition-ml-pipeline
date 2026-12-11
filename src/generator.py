"""Deterministic synthetic employee-attrition dataset."""

from __future__ import annotations

import math
import random

from .config import (
    CLASS_NAMES,
    DEPARTMENTS,
    EDUCATION,
    JOB_ROLES,
    OVERTIME,
    TARGET,
)

DEPARTMENT_EFFECT = {
    "Engineering": -0.14,
    "Sales": 0.38,
    "Support": 0.48,
    "Operations": 0.08,
    "HR": 0.24,
}
ROLE_EFFECT = {
    "Analyst": 0.07,
    "Manager": -0.24,
    "Engineer": -0.11,
    "Specialist": 0.14,
    "Coordinator": 0.22,
}


def _employee(rng: random.Random, index: int) -> dict:
    age = rng.randint(21, 60)
    monthly_income = round(rng.uniform(2200, 18000), 2)
    tenure_years = round(rng.triangular(0, 20, 4), 1)
    job_satisfaction = rng.randint(1, 4)
    work_life_balance = rng.randint(1, 4)
    overtime = rng.choices(OVERTIME, weights=[0.72, 0.28])[0]
    distance_from_home = round(rng.triangular(1, 60, 14), 1)
    num_promotions = rng.choices([0, 1, 2, 3, 4], weights=[0.42, 0.30, 0.16, 0.09, 0.03])[0]
    training_hours = round(rng.uniform(2, 90), 1)
    department = rng.choice(DEPARTMENTS)
    job_role = rng.choice(JOB_ROLES)
    education = rng.choices(EDUCATION, weights=[0.12, 0.48, 0.32, 0.08])[0]
    stock_options = rng.choices([0, 1, 2, 3], weights=[0.55, 0.25, 0.14, 0.06])[0]
    remote_ratio = float(rng.choice([0, 10, 25, 40, 60, 80, 100]))

    score = (
        -2.05
        + 1.70 * (overtime == "Yes")
        - 0.70 * (job_satisfaction - 2.5)
        - 0.50 * (work_life_balance - 2.5)
        + 0.028 * (distance_from_home - 20)
        - 0.00008 * (monthly_income - 8000)
        - 0.060 * (tenure_years - 5)
        - 0.22 * (num_promotions - 1.5)
        - 0.012 * (training_hours - 30)
        - 0.22 * (stock_options - 1)
        + DEPARTMENT_EFFECT[department]
        + ROLE_EFFECT[job_role]
        + rng.gauss(0, 0.55)
    )
    probability = 1.0 / (1.0 + math.exp(-score))
    label = int(rng.random() < probability)
    return {
        "employee_id": f"E{index:05d}",
        "age": age,
        "monthly_income": monthly_income,
        "tenure_years": tenure_years,
        "job_satisfaction": job_satisfaction,
        "work_life_balance": work_life_balance,
        "overtime": overtime,
        "distance_from_home": distance_from_home,
        "num_promotions": num_promotions,
        "training_hours": training_hours,
        "department": department,
        "job_role": job_role,
        "education": education,
        "stock_options": stock_options,
        "remote_ratio": remote_ratio,
        TARGET: label,
    }


def build_dataset(train_rows: int = 1600, test_rows: int = 400, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = [_employee(rng, index) for index in range(train_rows + test_rows)]
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["split"] = "train" if index < train_rows else "test"
        row["employee_id"] = f"E{index:05d}"
    return rows


def label_counts(rows: list[dict], split: str | None = None) -> dict[str, int]:
    selected = [row for row in rows if split is None or row["split"] == split]
    return {
        CLASS_NAMES[label]: sum(row[TARGET] == label for row in selected)
        for label in CLASS_NAMES
    }
