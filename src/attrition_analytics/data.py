"""Synthetic workforce-panel generator for the attrition project.

Run as:
    python -m attrition_analytics.data

Writes ``data/processed/workforce_panel.parquet`` (~20,000 rows).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"

DEPARTMENTS = ["Sales", "Engineering", "Operations", "HR", "Finance", "R&D"]
DEPT_WEIGHTS = [0.28, 0.30, 0.18, 0.08, 0.08, 0.08]

# Base monthly salary band per role-level (AED, monthly).
ROLE_BASE_INCOME = {1: 7000, 2: 11000, 3: 18000, 4: 28000, 5: 42000}


def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_workforce(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic synthetic workforce panel.

    The latent attrition score combines push factors (overtime, manager
    churn, low satisfaction, below-median pay, long commute) with
    protective factors (tenure × role-level, training hours).
    Calibrated so the base attrition rate sits near 17%.
    """
    rng = np.random.default_rng(seed)

    emp_id = np.arange(n)
    age = np.clip(rng.normal(35, 8, n).round().astype(int), 22, 62)
    tenure_yrs = np.clip(rng.exponential(scale=4.0, size=n), 0.1, 30.0).round(2)
    dept = rng.choice(DEPARTMENTS, size=n, p=DEPT_WEIGHTS)
    role_level = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.30, 0.30, 0.22, 0.13, 0.05])

    # Income scales with role-level + tenure; mild department drift.
    base = np.array([ROLE_BASE_INCOME[r] for r in role_level], dtype=float)
    tenure_bonus = 1.0 + 0.04 * tenure_yrs
    dept_drift = np.where(dept == "Engineering", 1.10,
                  np.where(dept == "Sales", 1.05,
                  np.where(dept == "R&D", 1.08, 1.0)))
    noise = rng.normal(1.0, 0.10, n).clip(0.7, 1.4)
    monthly_income = (base * tenure_bonus * dept_drift * noise).round(0)

    # Overtime: long-tail; Engineering + Sales overrepresented.
    base_overtime = rng.gamma(shape=2.2, scale=3.0, size=n)
    base_overtime += np.where(dept == "Sales", 4.0,
                       np.where(dept == "Engineering", 3.0, 0.0))
    overtime_pct = np.clip(base_overtime, 0, 40).round(1)

    # Satisfaction is partially anti-correlated with overtime.
    sat_latent = -0.08 * (overtime_pct - overtime_pct.mean()) + rng.normal(0, 1.0, n)
    satisfaction_1_5 = np.digitize(sat_latent, [-1.5, -0.5, 0.5, 1.5]) + 1
    satisfaction_1_5 = np.clip(satisfaction_1_5, 1, 5)

    # Training hours per year; higher role-levels get more.
    training_hrs_yr = np.clip(
        rng.normal(40 + 6 * role_level, 18, n), 0, 120
    ).round(1)

    distance_km = np.clip(rng.exponential(scale=12.0, size=n), 0, 70).round(1)
    manager_change_count = rng.poisson(lam=0.9, size=n).clip(0, 6)

    # Pay-versus-role-level median ratio (a derived push factor).
    role_med_income = pd.Series(monthly_income).groupby(role_level).transform("median").to_numpy()
    income_ratio = monthly_income / role_med_income

    # Latent attrition score — coefficients tuned to give ~17% base rate.
    z = (
        -1.55                                              # intercept
        + 0.045 * (overtime_pct - 6)                       # overtime push
        + 0.30 * (manager_change_count - 1)                # manager churn push
        + 0.32 * (3 - satisfaction_1_5)                    # low-sat push
        - 0.85 * (income_ratio - 1.0)                      # underpay push
        + 0.012 * (distance_km - 12)                       # commute push
        - 0.045 * (tenure_yrs - 4)                         # tenure protection
        - 0.08 * (role_level - 2)                          # seniority protection
        - 0.006 * (training_hrs_yr - 40)                   # L&D protection
        + rng.normal(0, 0.45, n)                           # noise
    )
    p = _logistic(z)
    attrited_label = (rng.uniform(0, 1, n) < p).astype(int)

    df = pd.DataFrame({
        "emp_id": emp_id,
        "age": age,
        "tenure_yrs": tenure_yrs,
        "dept": dept,
        "role_level": role_level,
        "monthly_income": monthly_income,
        "overtime_pct": overtime_pct,
        "satisfaction_1_5": satisfaction_1_5.astype(int),
        "training_hrs_yr": training_hrs_yr,
        "distance_km": distance_km,
        "manager_change_count": manager_change_count.astype(int),
        "attrited_label": attrited_label,
    })
    return df


def make_training_frame(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    df = generate_workforce(n=n, seed=seed)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "workforce_panel.parquet"
    df.to_parquet(out, index=False)
    return df


if __name__ == "__main__":
    df = make_training_frame()
    print(f"wrote {len(df):,} rows -> data/processed/workforce_panel.parquet")
    print(f"attrition base rate: {df['attrited_label'].mean():.3f}")
    print(df.head())
