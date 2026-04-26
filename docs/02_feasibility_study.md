# Feasibility Study — Employee Attrition Analytics

## 1. Data feasibility

### Synthetic workforce panel
- **Generator:** `src/attrition_analytics/data.py` — 20,000 employees, 12 fields, controlled attrition base rate ~17%.
- **Why synthetic:** dignity-by-design. The model must be reproducible by anyone in 30 seconds; no PII appears in the repo.
- **Realism levers:**
  - Overtime % drives short-tenure attrition.
  - Manager-change count above 2 lifts attrition risk.
  - Pay below role median lifts attrition risk; the size of the lift scales with tenure.
  - Satisfaction scores (1–5) and training hours blunt risk.
- **Validation against literature:** the marginal effects produced by the generator are tuned to be in the same direction and order of magnitude as the IBM HR Analytics benchmark.

## 2. Technical feasibility

| Component | Choice | Why |
|-----------|--------|-----|
| Model | LightGBM | Fast tabular GBM; native categorical support; works in Dataiku DSS |
| Calibration | Isotonic on val fold | Probabilities used in cost-of-action computations |
| Interpretability | SHAP TreeExplainer | Exact for tree models; cheap on CPU |
| Simulator | Vectorized perturb-and-rescore | < 1 s for 20k rows on a single CPU |
| Serving | FastAPI | Async; same shape as the rest of the portfolio |
| UI | Next.js + Tailwind | Client-side sliders bound to API |

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container (API) | ~$8 |
| 1× static UI | ~$0 |
| **Total** | **~$8/mo** |

A single retained mid-level hire saves ~1.5× annual salary. Saving one per quarter pays for many years of infra.

## 4. Operational feasibility
- **Retraining cadence:** monthly, scheduled GH Action.
- **Drift monitor:** PSI on top-5 LightGBM features; alert if PSI > 0.2.
- **Audit log:** every `/simulate_policy` call records input bundle hash + output deltas.

## 5. Ethical / legal feasibility
- **Decision-aid framing:** UI and API responses both include `disclaimer` text.
- **Counterfactual ≠ causal:** the simulator is explicitly framed as associative — methodology doc spells out the limitation.
- **Subgroup audit:** notebook 04 reports recall by department, role-level, and gender to guard against masked disparities.

## 6. Recommendation
**Go.** Synthetic data removes the privacy risk; LightGBM + SHAP + a vectorized simulator is a 2-week build; the framing is honest about what a what-if engine can and cannot say.
