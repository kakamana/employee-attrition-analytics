# Model Card — Employee Attrition Analytics

## Intended use
Decision-aid for People Analytics: rank employees by 12-month attrition risk, surface SHAP top-3 drivers per prediction, and simulate counterfactual outcomes under HR policy bundles. Never an automated employment-decision trigger.

## Training data
20,000-row synthetic workforce panel (`src/attrition_analytics/data.py`, seed=42). No PII, no real records.

## Model
Calibrated LightGBM (isotonic) on the 12-feature panel + 3 engineered features.
Hyperparameters tuned via Optuna on PR-AUC.

## Metrics (held-out test, populate after training)
| Metric | Target |
|--------|--------|
| ROC-AUC | ≥ 0.85 |
| PR-AUC | ≥ 0.50 |
| Recall @ top-15% | ≥ 60% |
| Brier score | ≤ 0.12 |
| Subgroup recall gap (dept) | ≤ 8 pts |
| Simulator p95 latency (20k rows) | < 1 s |

## Limitations
- **Synthetic data:** marginal effects are tuned to be directionally realistic but should be re-validated on any production data.
- **What-if is associative, not causal.** The simulator measures how the *model's* output changes; it does not estimate the real-world impact of an HR intervention.
- **No exit-interview NLP.** v1 is tabular only.

## Ethical considerations
- Decision-aid disclaimer returned on every API response.
- SHAP top-3 makes every prediction auditable.
- Subgroup recall audit (department, role-level) blocks release if gap > 8 pts.

## Retraining
- Monthly scheduled GH Action; trigger if PR-AUC drops > 5 pts or PSI > 0.2 on top-5 features.

## Ownership
- On-call DS: Asad
