"""Request and response contracts for the attrition API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EmployeeFeatures(BaseModel):
    age: int = Field(ge=18, le=70)
    monthly_income: float = Field(ge=1_000, le=30_000)
    tenure_years: float = Field(ge=0, le=40)
    job_satisfaction: int = Field(ge=1, le=4)
    work_life_balance: int = Field(ge=1, le=4)
    overtime: Literal["Yes", "No"]
    distance_from_home: float = Field(ge=0, le=100)
    num_promotions: int = Field(ge=0, le=10)
    training_hours: float = Field(ge=0, le=200)
    department: Literal["Engineering", "Sales", "Support", "Operations", "HR"]
    job_role: Literal["Analyst", "Manager", "Engineer", "Specialist", "Coordinator"]
    education: Literal["High School", "Bachelor", "Master", "PhD"]
    stock_options: int = Field(ge=0, le=3)
    remote_ratio: float = Field(ge=0, le=100)


class BatchPredictionRequest(BaseModel):
    employees: list[EmployeeFeatures] = Field(min_length=1, max_length=32)


class DriverItem(BaseModel):
    feature: str
    group: str
    importance: float


class PredictionResponse(BaseModel):
    label: int
    prediction: str
    probability: float
    risk_band: str
    confidence: float
    profile_flags: list[str]
    top_drivers: list[DriverItem]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class ModelInfoResponse(BaseModel):
    best_model: str
    threshold: float
    metrics: dict
    group_importance: list[dict]
    feature_importance: list[dict]
    examples: list[dict]
    class_names: dict[str, str]
    trained_at: str
