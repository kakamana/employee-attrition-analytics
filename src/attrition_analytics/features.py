"""Feature engineering pipeline for the attrition-analytics project."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "age",
    "tenure_yrs",
    "role_level",
    "monthly_income",
    "overtime_pct",
    "satisfaction_1_5",
    "training_hrs_yr",
    "distance_km",
    "manager_change_count",
]
EXTRA_NUMERIC = [
    "income_ratio",
    "manager_change_capped",
    "distance_fatigue",
]
CATEGORICAL_FEATURES = [
    "dept",
    "overtime_bucket",
    "tenure_bucket",
]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features used by the model and the what-if simulator."""
    out = df.copy()
    role_med = out.groupby("role_level")["monthly_income"].transform("median")
    out["income_ratio"] = out["monthly_income"] / role_med
    out["manager_change_capped"] = out["manager_change_count"].clip(upper=4)
    out["distance_fatigue"] = (out["distance_km"] > 25).astype(int)

    out["overtime_bucket"] = pd.cut(
        out["overtime_pct"],
        bins=[-0.001, 5.0, 15.0, 100.0],
        labels=["low", "medium", "high"],
    ).astype(str)
    out["tenure_bucket"] = pd.cut(
        out["tenure_yrs"],
        bins=[-0.001, 2.0, 6.0, 100.0],
        labels=["early", "mid", "senior"],
    ).astype(str)
    return out


def build_feature_pipeline() -> Pipeline:
    numeric = Pipeline(steps=[("scaler", StandardScaler())])
    categorical = Pipeline(
        steps=[("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES + EXTRA_NUMERIC),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("pre", pre)])


def all_feature_columns() -> list[str]:
    return NUMERIC_FEATURES + EXTRA_NUMERIC + CATEGORICAL_FEATURES
