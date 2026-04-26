# Evaluation Plan — Employee Attrition Analytics

## 1. Held-out test set
20% stratified holdout (Stratified on `attrited_label` × `dept`).

## 2. Primary scorecard
| Model | ROC-AUC | PR-AUC | Recall@15% | Brier |
|-------|---------|--------|-----------|-------|
| Logistic baseline | – | – | – | – |
| LightGBM | – | – | – | – |
| LightGBM + isotonic | – | – | – | – |

## 3. Calibration
- Reliability diagram with 10 bins
- Expected Calibration Error (ECE)
- Brier decomposition (reliability + resolution + uncertainty)

## 4. Subgroup recall audit
For each protected attribute (`dept`, `role_level`):
- recall, precision, FPR per subgroup
- gap = max − min across subgroups
- flag if gap > 8 pts

## 5. Simulator validation
- **Determinism:** identical inputs + same seed → identical outputs (assert in tests).
- **Monotonicity sanity:** stronger policy bundles must not increase at-risk count (e.g., raising the pay-lift from 0% → 10% should weakly reduce risk).
- **Stability:** Spearman rank correlation of risk before vs after a small perturbation > 0.9.

## 6. Counterfactual SHAP-driver shift
For each policy bundle, report the top-5 features whose mean SHAP value moved most (by absolute delta).

## 7. Robustness
- Drop `overtime_pct` → measure PR-AUC decay
- Inject 5% label noise → measure PR-AUC decay
- Halve the synthetic dataset → measure variance in headline metrics

## 8. Business impact simulation
- Budget per policy bundle (illustrative): pay-lift cost = lift_pct × wage_bill; training-floor cost = `n_employees × extra_hrs × hourly_rate`.
- Output table: bundle name, ΔAt-Risk count, ΔAt-Risk %, est. annual cost, est. annual saved-attrition value (1.5× annual salary × n).

## 9. Deployment readiness checklist
- [ ] PR-AUC and Recall@15% beat baseline targets
- [ ] Brier ≤ 0.12, ECE ≤ 0.05
- [ ] Subgroup recall gap ≤ 8 pts
- [ ] `/simulate_policy` returns before/after risk + SHAP drivers in < 1 s
- [ ] UI banner: "associative simulator, not causal estimate"
- [ ] Model card with what-if caveats published
