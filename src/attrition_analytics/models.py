"""LightGBM training, calibration, and SHAP plumbing."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .features import add_engineered, build_feature_pipeline

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def default_params() -> dict:
    return dict(
        objective="binary",
        n_estimators=500,
        num_leaves=63,
        learning_rate=0.05,
        min_child_samples=40,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def train_attrition_model(
    df: pd.DataFrame,
    y: pd.Series,
    params: dict | None = None,
    calibrate: bool = True,
) -> Pipeline:
    """Fit the LightGBM attrition classifier (with optional isotonic calibration).

    The resulting pipeline is self-contained: it accepts a raw frame, applies
    the engineered features, runs the column-transformer preproc, then scores.
    """
    params = params or default_params()

    base = LGBMClassifier(**params)
    if calibrate:
        clf = CalibratedClassifierCV(estimator=base, method="isotonic", cv=5)
    else:
        clf = base

    pipe = Pipeline(steps=[
        ("engineer", FunctionTransformer(add_engineered, validate=False)),
        ("preproc", build_feature_pipeline()),
        ("clf", clf),
    ])
    pipe.fit(df, y)
    return pipe


def get_tree_explainer(pipe: Pipeline):
    """Return a SHAP TreeExplainer wrapped around the trained LightGBM."""
    import shap

    clf = pipe.named_steps["clf"]
    # Unwrap CalibratedClassifierCV → grab one of the inner estimators.
    if hasattr(clf, "calibrated_classifiers_"):
        booster = clf.calibrated_classifiers_[0].estimator
    else:
        booster = clf
    return shap.TreeExplainer(booster)


def _preprocess(pipe: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Run the engineer + preproc steps and return the encoded matrix."""
    df_eng = pipe.named_steps["engineer"].transform(df)
    return pipe.named_steps["preproc"].transform(df_eng)


def shap_top_drivers(
    pipe: Pipeline,
    X_row: pd.DataFrame,
    k: int = 3,
) -> list[tuple[str, float]]:
    """Top-k SHAP drivers for a single-row dataframe."""
    explainer = get_tree_explainer(pipe)
    X_pre = _preprocess(pipe, X_row)
    sv = explainer.shap_values(X_pre)
    # LightGBM binary returns a 2D array; pick positive class if list returned.
    if isinstance(sv, list):
        sv_use = sv[1] if len(sv) == 2 else sv[0]
    else:
        sv_use = sv
    vals = sv_use[0]
    feat_names = pipe.named_steps["preproc"].get_feature_names_out()
    idx = np.argsort(-np.abs(vals))[:k]
    return [(feat_names[i], float(vals[i])) for i in idx]


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)
