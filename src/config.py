"""Project paths and employee-attrition settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
DATASET_PATH = DATA_DIR / "employees.csv"

RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 3
DECISION_THRESHOLD = 0.5

TARGET = "attrition"
CLASS_NAMES = {0: "retention", 1: "attrition"}
CLASS_LABELS = [0, 1]

NUMERIC_FEATURES = [
    "age",
    "monthly_income",
    "tenure_years",
    "job_satisfaction",
    "work_life_balance",
    "distance_from_home",
    "num_promotions",
    "training_hours",
    "stock_options",
    "remote_ratio",
]
CATEGORICAL_FEATURES = ["department", "job_role", "education", "overtime"]
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

DEPARTMENTS = ["Engineering", "Sales", "Support", "Operations", "HR"]
JOB_ROLES = ["Analyst", "Manager", "Engineer", "Specialist", "Coordinator"]
EDUCATION = ["High School", "Bachelor", "Master", "PhD"]
OVERTIME = ["No", "Yes"]

FEATURE_GROUPS = {
    "compensation": ["monthly_income", "stock_options"],
    "wellbeing": ["job_satisfaction", "work_life_balance", "overtime"],
    "career": ["tenure_years", "num_promotions", "training_hours", "job_role", "department"],
    "logistics": ["distance_from_home", "remote_ratio"],
    "background": ["age", "education"],
}
