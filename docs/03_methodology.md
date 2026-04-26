# Methodology — Employee Attrition Analytics

Three components: a **gradient-boosted classifier**, a **SHAP explainer**, a **policy what-if simulator**.

---

## 1. EDA plan
- Attrition base rate overall and by `dept`, `role_level`, `overtime_pct` decile, `satisfaction_1_5`.
- Distribution of `tenure_yrs`, `monthly_income`, `distance_km`, `training_hrs_yr`.
- Correlation heatmap on numeric features; spot multicollinearity.
- Target leakage check: nothing post-decision allowed in the feature set.

## 2. Feature engineering
- **Pay vs role-level median:** $\text{income\_ratio} = \dfrac{\text{monthly\_income}}{\text{median(monthly\_income} \mid \text{role\_level)}}$.
- **Overtime intensity buckets:** `low` (< 5%), `medium` (5–15%), `high` (> 15%).
- **Tenure buckets:** `early` (< 2 y), `mid` (2–6 y), `senior` (> 6 y).
- **Manager-change saturation:** $\min(\text{manager\_change\_count}, 4)$ to truncate the long tail.
- **Distance fatigue flag:** $\mathbb{1}[\text{distance\_km} > 25]$.
- **Preprocessor:** `StandardScaler` on numerics + `OneHotEncoder(handle_unknown="ignore")` on categoricals.

## 3. Who will quit — LightGBM classifier

Binary target $y \in \{0,1\}$ = attrition within 12 months.

LightGBM minimizes the regularized binary log-loss:

$$
\mathcal{L} = \sum_i \big[ y_i \log p_i + (1-y_i) \log(1-p_i) \big] + \Omega(f)
$$

with leaf-wise growth and the standard split-gain:

$$
\text{Gain} = \tfrac{1}{2}\Big[\tfrac{G_L^2}{H_L+\lambda} + \tfrac{G_R^2}{H_R+\lambda} - \tfrac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big] - \gamma.
$$

**Hyperparameters (starting point, refined via Optuna):**
- `num_leaves=63`, `max_depth=-1`, `learning_rate=0.05`
- `n_estimators=500`, `min_child_samples=40`, `reg_lambda=1.0`
- `class_weight="balanced"` to offset the ~17% base rate
- `early_stopping_rounds=30` on a val PR-AUC

**Calibration:** isotonic regression on a held-out val fold so reported probabilities are decision-grade.

## 4. Why — SHAP

For a tree ensemble $f$, the SHAP value of feature $j$ for instance $x$ is the conditional-expectation contribution:

$$
\phi_j(x) = \sum_{S \subseteq F\setminus\{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!} \big[ f_{S\cup\{j\}}(x) - f_S(x) \big].
$$

`TreeExplainer` computes this exactly in polynomial time. We return the top-3 by absolute value per prediction with a natural-language template:

| Feature | Template |
|---------|----------|
| `overtime_pct` | "Overtime intensity above peers" |
| `income_ratio` | "Pay below role-level median" |
| `manager_change_count` | "Multiple manager changes recently" |
| `satisfaction_1_5` | "Low satisfaction score" |
| `training_hrs_yr` | "Below-median L&D investment" |
| `distance_km` | "Long commute" |
| `tenure_yrs` | "Early-tenure employee" |

## 5. Policy what-if simulator

Given the trained classifier $f$, a current-state matrix $X \in \mathbb{R}^{n\times d}$, and a policy $\pi$ that maps a feature vector to a perturbed feature vector ($x \mapsto \pi(x)$), the simulator computes:

$$
\Delta_\pi = \frac{1}{n} \sum_{i=1}^n \big( \mathbb{1}[f(\pi(x_i)) > \tau] - \mathbb{1}[f(x_i) > \tau] \big)
$$

with operating threshold $\tau$ chosen to capture the top-15% of risk in the current state. The API also returns the **per-feature contribution change** by averaging SHAP deltas:

$$
\overline{\Delta\phi_j} = \frac{1}{n} \sum_i \big( \phi_j(\pi(x_i)) - \phi_j(x_i) \big).
$$

**Caveat:** $\Delta_\pi$ is **associative**, not causal. The simulator answers *"how does the model's risk score change if we move features"*, not *"what would actually happen if HR enacted the policy"*. The methodology is explicit; the UI and API surface this in plain English.

### Supported policy levers (v1)
| Lever key | Perturbation | Notes |
|-----------|--------------|-------|
| `overtime_cap_pct` | `overtime_pct = min(overtime_pct, cap)` | cap in [0, 100] |
| `pay_lift_pct` | `monthly_income *= (1 + pct/100)` | applied bottom-up by role-level |
| `training_floor_hrs` | `training_hrs_yr = max(training_hrs_yr, floor)` | hours per year |
| `manager_stabilize` | `manager_change_count = min(manager_change_count, 1)` | cap manager churn |
| `relocate_assist_km` | `distance_km = min(distance_km, threshold)` | commute relief |

## 6. Cross-validation
- 5-fold StratifiedKFold on attrition label.
- Inner loop: Optuna TPE on `num_leaves`, `learning_rate`, `min_child_samples`, `reg_lambda` (40 trials, val PR-AUC objective).

## 7. Evaluation metrics
| Layer | Primary | Secondary |
|-------|---------|-----------|
| Classifier | PR-AUC, Recall@15% | ROC-AUC, Brier, ECE |
| Simulator | ΔAt-Risk delta consistency across seeds | per-policy SHAP contribution shift |
| Fairness | recall gap by `dept`, `role_level` | < 8 pts |

## 8. References
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, 2017.
- Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions*, 2017.
- Lundberg et al., *From Local Explanations to Global Understanding with Explainable AI for Trees*, 2020.
- Pearl, *Causality*, 2009 — for the why-not-causal disclaimer.
