"""Inference + policy what-if simulator."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import models

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

DRIVER_TEMPLATES = {
    "overtime_pct": "Overtime intensity above peers",
    "overtime_bucket": "Overtime bucket flagged",
    "income_ratio": "Pay below role-level median",
    "monthly_income": "Pay level out of band",
    "manager_change_count": "Multiple manager changes recently",
    "manager_change_capped": "Multiple manager changes recently",
    "satisfaction_1_5": "Low satisfaction score",
    "training_hrs_yr": "Below-median L&D investment",
    "distance_km": "Long commute",
    "distance_fatigue": "Long commute (fatigue threshold)",
    "tenure_yrs": "Early-tenure employee",
    "tenure_bucket": "Tenure bucket flagged",
    "role_level": "Role-level effect",
    "age": "Age cohort effect",
    "dept": "Department-level effect",
}


def _humanize_feature(raw: str) -> str:
    base = raw.split("__")[-1]
    base = base.split("_")[0] if base.startswith("dept_") else base
    return DRIVER_TEMPLATES.get(base, base.replace("_", " "))


@lru_cache(maxsize=1)
def _load_pipeline():
    return models.load("attrition_lgbm.pkl")


@lru_cache(maxsize=1)
def _load_workforce() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "processed" / "workforce_panel.parquet")


def predict_employee(employee: dict) -> dict:
    """Single-employee scoring with SHAP top-3."""
    pipe = _load_pipeline()
    X = pd.DataFrame([employee])
    p = float(pipe.predict_proba(X)[:, 1][0])
    drivers = models.shap_top_drivers(pipe, X, k=3)
    return dict(
        attrition_prob_12m=p,
        top_risk_factors=[_humanize_feature(name) for name, _ in drivers],
    )


# ---------------------------------------------------------------------------
# Policy what-if engine
# ---------------------------------------------------------------------------

@dataclass
class PolicyChange:
    """Configurable policy bundle."""
    overtime_cap_pct: float | None = None       # cap overtime_pct to this value
    pay_lift_pct: float | None = None           # raise monthly_income by pct
    pay_lift_role_levels: list[int] = field(default_factory=lambda: [1, 2])
    training_floor_hrs: float | None = None     # floor for training_hrs_yr
    manager_stabilize: bool = False             # cap manager_change_count to 1
    relocate_assist_km: float | None = None     # cap distance_km

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if self.overtime_cap_pct is not None:
            out["overtime_pct"] = out["overtime_pct"].clip(upper=self.overtime_cap_pct)
        if self.pay_lift_pct is not None and self.pay_lift_pct > 0:
            mask = out["role_level"].isin(self.pay_lift_role_levels)
            out.loc[mask, "monthly_income"] = (
                out.loc[mask, "monthly_income"] * (1.0 + self.pay_lift_pct / 100.0)
            )
        if self.training_floor_hrs is not None:
            out["training_hrs_yr"] = out["training_hrs_yr"].clip(lower=self.training_floor_hrs)
        if self.manager_stabilize:
            out["manager_change_count"] = out["manager_change_count"].clip(upper=1)
        if self.relocate_assist_km is not None:
            out["distance_km"] = out["distance_km"].clip(upper=self.relocate_assist_km)
        return out


def simulate_policy(
    policy: PolicyChange,
    workforce: pd.DataFrame | None = None,
    risk_threshold_quantile: float = 0.85,
) -> dict:
    """Re-score the workforce under a policy bundle and return ΔAt-Risk + drivers.

    Returns
    -------
    dict with keys:
      employees_at_risk_before, employees_at_risk_after, expected_change,
      mean_risk_before, mean_risk_after, shap_drivers (top-5 by |Δmean SHAP|),
      threshold
    """
    pipe = _load_pipeline()
    if workforce is None:
        workforce = _load_workforce()

    X_now = workforce.drop(columns=["attrited_label"], errors="ignore")
    X_after = policy.apply(X_now)

    p_now = pipe.predict_proba(X_now)[:, 1]
    p_after = pipe.predict_proba(X_after)[:, 1]

    threshold = float(np.quantile(p_now, risk_threshold_quantile))
    at_risk_before = int((p_now > threshold).sum())
    at_risk_after = int((p_after > threshold).sum())

    drivers = _policy_shap_drivers(pipe, X_now, X_after, k=5)
    return dict(
        employees_at_risk_before=at_risk_before,
        employees_at_risk_after=at_risk_after,
        expected_change=at_risk_after - at_risk_before,
        mean_risk_before=float(p_now.mean()),
        mean_risk_after=float(p_after.mean()),
        threshold=threshold,
        shap_drivers=drivers,
    )


def _policy_shap_drivers(
    pipe,
    X_before: pd.DataFrame,
    X_after: pd.DataFrame,
    k: int = 5,
    sample: int = 800,
) -> list[dict]:
    """Top-k features by |Δmean SHAP| under the policy.

    Sub-samples for speed; full-workforce SHAP is feasible but unnecessary
    for a directional driver list.
    """
    explainer = models.get_tree_explainer(pipe)
    n = min(sample, len(X_before))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_before), size=n, replace=False)

    Xb = models._preprocess(pipe, X_before.iloc[idx])
    Xa = models._preprocess(pipe, X_after.iloc[idx])

    def _vals(sv):
        return sv[1] if isinstance(sv, list) and len(sv) == 2 else (sv[0] if isinstance(sv, list) else sv)

    sv_b = _vals(explainer.shap_values(Xb))
    sv_a = _vals(explainer.shap_values(Xa))
    delta = sv_a.mean(axis=0) - sv_b.mean(axis=0)
    feat_names = pipe.named_steps["preproc"].get_feature_names_out()
    order = np.argsort(-np.abs(delta))[:k]
    return [
        {
            "feature": _humanize_feature(feat_names[i]),
            "mean_shap_delta": float(delta[i]),
        }
        for i in order
    ]
