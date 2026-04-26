# Business Requirements — Employee Attrition Analytics

## 1. Problem Statement
A People Analytics team needs a model that does two things at once: (a) **rank** the workforce by 12-month attrition risk and (b) **simulate** how that ranking changes if HR pulls a specific lever (cap overtime at 15%, lift the lowest pay band by 8%, double L&D hours for high-risk roles). Executives need the simulator more than the score — they have to defend a budget.

## 2. Stakeholders

| Role | Interest | Success criterion |
|------|----------|-------------------|
| Head of People Analytics | Ship interpretable model | SHAP top-3 in every prediction |
| HR Operations | Plan retention spend | Quantified ΔAt-Risk per policy bundle |
| Finance | Budget retention initiatives | Cost/benefit table per lever |
| Business unit leads | Targeted action lists | Per-department risk decomposition |

## 3. Business Objectives
1. Deliver a calibrated 12-month attrition risk per employee (ROC-AUC ≥ 0.85, PR-AUC ≥ 0.50).
2. Provide a **policy what-if API** that perturbs a configurable bundle of features and recomputes risk in under a second for 20k employees.
3. Every prediction returns the **top-3 SHAP drivers**.
4. Counterfactual stability: same input + same policy bundle returns the same outputs across runs (deterministic seed).

## 4. KPIs

| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| ROC-AUC | held-out test | ≥ 0.85 | 0.74 |
| PR-AUC | held-out test | ≥ 0.50 | 0.32 |
| Recall @ top-15% | early-warning quality | ≥ 60% | 41% |
| Brier score | calibration | ≤ 0.12 | 0.18 |
| Simulator latency (20k rows) | full-workforce re-score | ≤ 1.0 s | n/a |

## 5. Scope
**In scope:** salaried employees with ≥ 90 days tenure; 12-month attrition window; tabular features (no NLP from exit interviews in v1).
**Out of scope:** contractors, interns, free-text exit-interview signals, pay-equity audit (handled by a separate project).

## 6. Constraints & Assumptions
- **Privacy:** synthetic dataset only — no PII; reproducible with seed 42.
- **Explainability:** every prediction ships with SHAP top-3.
- **Latency:** policy-simulation endpoint must complete a 20k-employee re-score in < 1 s on a single CPU.
- **Stack:** sklearn + LightGBM + SHAP. No GPU. Dataiku DSS importable.

## 7. Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| What-if interpreted as causal | High | High | UI banner: "associative simulator, not causal estimate" |
| LightGBM over-fits noise | Medium | Medium | Early-stopping + 5-fold CV |
| Skewed department mix | Medium | Medium | Stratified split + per-department subgroup recall |
| Policy bundle hides trade-offs | Medium | High | Always return ΔAt-Risk + ΔBudget side-by-side |

## 8. Timeline
- **Week 1** — Synthetic generator + EDA
- **Week 2** — LightGBM baseline, calibration
- **Week 3** — SHAP wrapper, policy what-if engine
- **Week 4** — API + UI + model card
