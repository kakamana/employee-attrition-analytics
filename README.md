# Employee Attrition Analytics — Interpretable ML + Policy What-If

> **From "who will leave" to "what would change if we acted".** A LightGBM + SHAP attrition model with a policy-simulation engine that re-scores the workforce under counterfactual HR levers (overtime caps, pay-band lifts, training budgets).

![Python](https://img.shields.io/badge/python-3.11-blue) ![LightGBM](https://img.shields.io/badge/LightGBM-4.x-success) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![License](https://img.shields.io/badge/license-MIT-green)

## Why this project
- Most attrition models stop at a probability — useful for triage, useless for budgeting. This one lets a People Analytics team ask: *"if we cap overtime at 15% and lift the lowest pay band by 8%, how many at-risk employees does that move to safe?"*
- The model is **LightGBM** (fast tabular gradient boosting) with **SHAP** for global and local interpretability, wrapped in a **policy what-if engine** that perturbs a configurable feature set and recomputes risk on the full workforce.
- This sits in the `01_classical_ml` track. The HR-vertical sibling at `00_hr_talent_future_of_work/H01_predictive_attrition/` is an HR-Business-Partner cockpit — different framing.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — LightGBM + SHAP + What-If](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/attrition_analytics/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)

## Headline results (target)

| Metric | Baseline (logistic) | LightGBM + SHAP | Target |
|---|---|---|---|
| ROC-AUC | 0.74 | **0.86** | +12 pts |
| PR-AUC | 0.32 | **0.51** | +19 pts |
| Recall @ top-15% | 41% | **62%** | +21 pts |
| Brier score | 0.18 | **0.11** | well-calibrated |
| Counterfactual stability (Δ-rank corr.) | n/a | **> 0.9** | what-if engine usable |

## Quickstart

```bash
pip install -e ".[dev]"
python -m attrition_analytics.data         # generates 20,000-row synthetic workforce panel
jupyter lab notebooks/                     # 01_eda → 02_features → 03_model → 04_eval
uvicorn api.main:app --reload              # FastAPI on :8000
cd ui && npm install && npm run dev        # Next.js on :3000
```

## Stack
Python · pandas · scikit-learn · **LightGBM** · **SHAP** · matplotlib · seaborn · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR
