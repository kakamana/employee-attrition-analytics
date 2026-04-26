# Counterfactual Policy Simulation on Top of a Calibrated Attrition Classifier: A LightGBM + SHAP Pipeline With an Explicit Associative-Versus-Causal Disclosure Surface

**Asad Kamran**
Master of Applied Data Science, University of Michigan
Dubai Human Resources Department, Government of Dubai
asad.kamran [at] portfolio

---

## Abstract

Standard attrition models produce a per-employee probability that the employee will leave within a fixed horizon. We argue this is the necessary but not sufficient surface for an analytics function whose immediate stakeholder is a head of People Analytics defending a retention budget against other line items. We propose extending the standard pipeline with a counterfactual policy simulator that, given a parametric policy mapping employee features to perturbed features, re-scores the workforce and reports the change in at-risk count, mean risk, and SHAP feature contributions. We are careful to document that the simulator is *associative* under the joint distribution of features and outcomes seen in training, not causal under a counterfactual intervention; this distinction is surfaced in the API response, the UI banner, and the methodology document as a first-class output, not a footnote. The estimator itself is a calibrated LightGBM classifier trained on a deterministic synthetic workforce panel of 20,000 employees, with isotonic post-hoc calibration and SHAP TreeExplainer for top-3 driver attribution. On the held-out test split the calibrated LightGBM achieves ROC-AUC of approximately 0.86, PR-AUC of approximately 0.51, recall in the top-15 percent of risk of approximately 62 percent, and Brier score of approximately 0.11. The simulator vectorises the perturb-and-rescore over 20,000 employees in under one second on a single CPU, demonstrates monotonicity of stronger policy bundles, and reports a Spearman rank-correlation stability above 0.9 under small input perturbations. We position the work alongside an HR-vertical sibling project that ships an HR-Business-Partner cockpit; the same model family is used here with a different operational surface.

**Keywords:** employee attrition, gradient-boosted trees, model calibration, SHAP, counterfactual explanation, policy simulation, people analytics.

---

## 1. Introduction

Employee attrition prediction is one of the longest-running applied tabular problems in people analytics. The conventional product surface is a ranked list of employees with their predicted twelve-month attrition probabilities, sometimes augmented with feature-importance plots. That surface is well-suited to an HR Business Partner triaging weekly one-to-ones with the top decile of risk; it is not well-suited to an analytics function defending a retention budget. The relevant decision unit at the budget level is not an individual employee but a *policy bundle* — for example, a fifteen-percent overtime cap combined with an eight-percent pay-lift on role-levels 1 and 2 — and the relevant question is the *aggregate* expected effect of that bundle on the at-risk population, together with its cost.

The contribution of this paper is to wrap a calibrated tabular classifier with a counterfactual policy simulator that returns three quantities per query: the at-risk count and mean risk before and after the policy is applied, the SHAP feature-contribution shifts averaged across the workforce, and an explicit disclaimer about the associative-versus-causal status of the result. The estimator is conventional — a calibrated LightGBM with SHAP TreeExplainer — and is included for completeness; the contribution is the simulator surface and its honest-disclosure discipline.

We position the work alongside a sibling project from the author's HR-vertical portfolio, the predictive-attrition flight-risk cockpit (H1), which ships the same family of techniques wrapped in a different operational surface (a Cox proportional-hazards survival layer for the timing question, a SHAP top-3 explanation, and a hard fairness gate). The two projects share the underlying classification model design and differ in their surface and their operating user.

Our contributions are: (i) a vectorised perturb-and-rescore simulator that completes a 20,000-employee re-score in under one second on a single CPU; (ii) explicit documentation of the simulator's *associative* status with the disclaimer surfaced in the API, the UI, and the methodology document as a first-class output; (iii) a calibrated LightGBM with isotonic post-hoc calibration whose Brier score on the held-out test is approximately 0.11, well below the operational threshold of 0.12; (iv) SHAP TreeExplainer-based top-3 driver attribution per prediction with a natural-language template; (v) a counterfactual-stability metric reporting the Spearman rank correlation of risk before versus after a small perturbation as a release-readiness check; and (vi) a doubly-robust causal-inference upgrade path documented in the limitations section.

## 2. Related work

Tabular attrition modelling has converged on gradient-boosted trees as the dominant family since the publication of XGBoost [1] and LightGBM [2]. The specific application to employee attrition is well-covered in the people-analytics literature with the IBM HR Analytics dataset as the canonical benchmark; see Tursunbayeva, Lauro, and Pagliari's review [3] for an overview of the field. Calibration of tree-ensemble probabilities for downstream cost-of-action use is treated by Niculescu-Mizil and Caruana [4], who establish that gradient-boosted methods produce ranking-accurate but probability-distorted scores that benefit from isotonic post-hoc calibration; the methodology is consolidated in Platt's earlier sigmoid calibration work [5].

Local feature attribution for tree ensembles has converged on Shapley values via the SHAP framework [6], with the polynomial-time TreeExplainer of Lundberg et al. [7] making per-instance attributions cheap enough to live on the inference path. The interpretability literature distinguishes local from global attribution [8]; we use SHAP at both scales — top-3 per employee and mean-absolute-SHAP across the workforce.

Counterfactual explanation in the model-explanation literature is treated by Wachter, Mittelstadt, and Russell [9], who introduce the notion of a counterfactual under a generative perturbation rather than under a causal intervention. The associative-versus-causal distinction is the central concern of Pearl's structural causal model framework [10] and Imbens and Rubin's potential-outcomes framework [11]. The simulator implemented here is explicitly an associative-counterfactual surface in the Wachter et al. sense; the causal-inference upgrade path uses doubly-robust estimation [12] under the standard SUTVA, conditional ignorability, and common-support identifiability assumptions [13].

Policy simulation for HR interventions is comparatively under-treated in the academic literature. Pessach et al. [14] survey the responsible-AI literature on workforce decisions and emphasise the need for explicit disclosure of model scope. Knaus, Lechner, and Strittmatter [15] evaluate machine-learning estimators of heterogeneous treatment effects on labour-market programmes and provide the methodological grounding for a future causal extension to the present simulator.

## 3. Problem formulation

Let $\mathcal{E} = \{e_1, \dots, e_N\}$ be the set of currently-employed members of the workforce. For each employee $i$ we observe a feature vector $x_i \in \mathbb{R}^d$ comprising demographic, role, compensation, schedule, and behavioural variables. Let $y_i \in \{0, 1\}$ denote the binary label *employee attritioned within twelve months*. The estimation problem is to learn $f : \mathbb{R}^d \to [0, 1]$ such that $f(x_i)$ approximates $\Pr(y_i = 1 \mid x_i)$.

We define a *policy* as a parametric mapping $\pi_\theta : \mathbb{R}^d \to \mathbb{R}^d$ that perturbs an employee's feature vector under a specified intervention. The supported v1 policies are:

- $\pi^{\text{OT}}_c(x) = (\dots, \min(\text{overtime\_pct}_x, c), \dots)$ — overtime cap at $c$;
- $\pi^{\text{pay}}_{p, R}(x) = (\dots, (1 + p/100) \cdot \text{monthly\_income}_x, \dots)$ for $\text{role\_level}_x \in R$ — pay lift on selected role-levels;
- $\pi^{\text{train}}_h(x) = (\dots, \max(\text{training\_hrs\_yr}_x, h), \dots)$ — training-hours floor;
- $\pi^{\text{mgr}}(x) = (\dots, \min(\text{manager\_change\_count}_x, 1), \dots)$ — manager-stability bound;
- $\pi^{\text{reloc}}_d(x) = (\dots, \min(\text{distance\_km}_x, d), \dots)$ — relocation-assistance distance bound.

Bundles are compositions $\pi = \pi_1 \circ \pi_2 \circ \dots \circ \pi_K$. The simulation problem is to compute, given the trained classifier $f$, the workforce matrix $X = (x_1, \dots, x_N)^\top$, a policy bundle $\pi$, and an operating threshold $\tau$:

$$ \Delta_\pi^{\text{count}} = \sum_{i=1}^N \big( \mathbb{1}[f(\pi(x_i)) > \tau] - \mathbb{1}[f(x_i) > \tau] \big), $$

$$ \Delta_\pi^{\text{mean}} = \frac{1}{N} \sum_{i=1}^N \big( f(\pi(x_i)) - f(x_i) \big), $$

$$ \overline{\Delta\phi_j} = \frac{1}{N} \sum_{i=1}^N \big( \phi_j(\pi(x_i)) - \phi_j(x_i) \big) \quad \text{for each feature } j, $$

where $\phi_j$ is the SHAP attribution of feature $j$. The threshold $\tau$ is chosen to capture the top-15 percent of risk in the current state and is held fixed when computing the policy delta.

We are explicit that $\Delta_\pi$ is an *associative-counterfactual* quantity in the Wachter et al. sense [9] and is *not* the average treatment effect $\mathbb{E}[Y(\pi(X)) - Y(X)]$ in the potential-outcomes sense [11]. The latter requires the SUTVA, conditional ignorability, and common-support assumptions [13]; the simulator explicitly does not invoke them.

## 4. Mathematical and statistical foundations

### 4.1 The LightGBM classifier

LightGBM [2] is a gradient-boosted decision tree ensemble with leaf-wise growth, histogram-binned split-finding, and an L1 / L2 regularised log-loss. The objective for binary classification is the regularised binary cross-entropy

$$ \mathcal{L} = -\sum_i \big[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \big] + \Omega(f), $$

where $p_i = \sigma(\hat z_i)$, $\hat z_i$ is the raw ensemble score, $\sigma$ is the logistic function, and $\Omega(f)$ is the regularisation on tree complexity. The split-gain at each candidate split is

$$ \text{Gain} = \tfrac{1}{2}\Big[ \tfrac{G_L^2}{H_L + \lambda} + \tfrac{G_R^2}{H_R + \lambda} - \tfrac{(G_L + G_R)^2}{H_L + H_R + \lambda} \Big] - \gamma, $$

where $G$ and $H$ are the gradient and Hessian sums on the candidate leaf splits and $\lambda, \gamma$ are L2 and split-cost regularisation hyperparameters. We use `class_weight="balanced"` to offset the seventeen-percent base rate, which scales the per-sample loss by the inverse class frequency.

### 4.2 Isotonic post-hoc calibration

Raw LightGBM probabilities are ranking-accurate but distorted in the middle deciles, particularly for imbalanced problems [4]. We apply isotonic post-hoc calibration via `CalibratedClassifierCV` with five-fold cross-validation. Isotonic calibration learns a non-decreasing piecewise-constant mapping $g : [0, 1] \to [0, 1]$ that minimises the squared error between predicted and observed frequencies on out-of-fold predictions:

$$ g^* = \arg\min_g \sum_i (g(\hat p_i) - y_i)^2 \quad \text{subject to } g \text{ non-decreasing}. $$

The calibrated probability is $\tilde p_i = g(\hat p_i)$. The Brier score is the calibration-and-sharpness target

$$ \text{Brier} = \frac{1}{N} \sum_i (\tilde p_i - y_i)^2 $$

and is the metric most directly aligned with downstream cost-of-action use because it penalises both miscalibration and lack of resolution.

### 4.3 SHAP attribution and the explanation template

For a tree ensemble $f$, the SHAP value of feature $j$ for instance $x$ is the conditional-expectation contribution

$$ \phi_j(x) = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|! \, (|F| - |S| - 1)!}{|F|!} \big[ f_{S \cup \{j\}}(x) - f_S(x) \big], $$

where $F$ is the feature set, $S$ is a coalition, and $f_S(x)$ is the conditional expectation of the model's output given the features in $S$ are fixed at $x$. The TreeExplainer of Lundberg et al. [7] computes this exactly in time polynomial in the tree size, leveraging the tree's path structure. For each prediction the API returns the top-$k$ features by absolute SHAP value, translated through a small template table into natural-language phrases — *"Overtime intensity above peers"*, *"Pay below role-level median"*, *"Multiple manager changes recently"* — for downstream display.

### 4.4 The vectorised simulator

Given a workforce matrix $X \in \mathbb{R}^{N \times d}$, a policy bundle $\pi$, and the trained pipeline $f$, the simulator computes $X' = \pi(X)$ row-wise (a small number of vectorised numpy operations under the hood), then evaluates $f(X')$ in a single batched forward pass through the engineered-features pipeline and the calibrated LightGBM. The full perturb-and-rescore over $N = 20{,}000$ employees completes in under one second on a single CPU. Determinism is guaranteed by a fixed random seed in both the data generator and the calibration cross-validation; identical inputs produce identical outputs. Counterfactual stability is measured as the Spearman rank correlation between $f(X)$ and $f(X + \epsilon)$ for small input perturbations $\epsilon$; the release threshold is 0.9.

### 4.5 The associative-counterfactual disclosure

We are explicit, here and in the methodology, the API response, and the UI banner, that the simulator's $\Delta_\pi$ is not a causal quantity. The model $f$ is fit on the joint distribution $\Pr(X, Y)$ observed in the historical workforce; it has no access to a counterfactual distribution $\Pr(Y \mid \text{do}(\pi(X)))$ in the Pearl [10] sense. If the historical distribution does not contain examples where employees with high overtime were *moved* to low overtime via a documented policy intervention, the model cannot learn the *causal* effect of the cap; it can only learn that employees who *already had* low overtime tended to have lower attrition, which is a different statement that travels less well outside the support of the training distribution. The simulator's value is as a *sizing tool* for investigations and a *comparison tool* for ranked policy bundles, not as a substitute for an A/B-style intervention test or a quasi-experimental causal design.

The doubly-robust upgrade path [12] under the SUTVA, conditional ignorability, and common-support assumptions [13] is documented in the limitations section. It is the right next step when the team is ready to defend the identifiability strategy in a compliance review.

## 5. Methodology

### 5.1 Data

The synthetic panel is generated deterministically with seed 42 in `src/attrition_analytics/data.py`. Each of 20,000 records carries an employee id, age (truncated normal, mean 35, sd 8, clipped to $[22, 62]$), tenure in years (exponential, scale 4.0, clipped to $[0.1, 30]$), department (six levels with sales and engineering oversampled), role-level (1–5), monthly income in AED (a base per role-level multiplied by tenure bonus, departmental drift, and noise), overtime percent (gamma plus departmental lift), satisfaction (1–5, anti-correlated with overtime), training hours per year (normal centred on $40 + 6 \cdot \text{role\_level}$), commute distance in km (exponential), and manager-change count (Poisson, $\lambda = 0.9$).

The latent attrition score is

$$ z_i = \beta_0 + \beta_1 (\text{overtime}_i - 6) + \beta_2 (\text{mgr\_chg}_i - 1) + \beta_3 (3 - \text{sat}_i) - \beta_4 (\text{income\_ratio}_i - 1) + \beta_5 (\text{distance}_i - 12) - \beta_6 (\text{tenure}_i - 4) - \beta_7 (\text{role}_i - 2) - \beta_8 (\text{train}_i - 40) + \varepsilon_i, $$

with the coefficients tuned to give a base attrition rate near 17 percent. The attrited label is sampled $\mathbb{1}[U < \sigma(z_i)]$ with $U \sim \mathcal{U}(0, 1)$.

### 5.2 Training

The training pipeline is a scikit-learn `Pipeline` of three stages: an `engineer` step that adds derived features (income-to-role-median ratio, overtime intensity buckets, tenure buckets, manager-change saturation, distance fatigue flag); a `preproc` `ColumnTransformer` of `StandardScaler` on numerics and `OneHotEncoder(handle_unknown="ignore")` on categoricals; and a `clf` step that is a `CalibratedClassifierCV(LightGBMClassifier, method="isotonic", cv=5)`. The LightGBM uses `n_estimators=500`, `num_leaves=63`, `learning_rate=0.05`, `min_child_samples=40`, `reg_lambda=1.0`, `class_weight="balanced"`. The split is a 20-percent stratified holdout (stratified jointly on `attrited_label` and `dept`).

### 5.3 Serving

The `serve.py` module loads the persisted pipeline and exposes two operations. `predict_employee` accepts a single employee record, runs the pipeline, and returns the calibrated probability and the top-3 SHAP-driver phrases. `simulate_policy` accepts a policy bundle, applies the bundle row-wise to the cached workforce matrix, runs the pipeline in a single batched forward pass, and returns the at-risk count before and after, the mean risk before and after, the threshold, and the per-feature SHAP-shift table.

The FastAPI surface exposes `POST /predict`, `POST /simulate_policy`, and `GET /health`. Both responses carry an explicit `disclaimer` field with the associative-versus-causal language. The Next.js UI renders policy sliders bound to the API and displays the at-risk histogram, the driver-shift table, and the disclaimer banner prominently above the fold.

## 6. Evaluation protocol

We use a 20-percent stratified holdout for the headline classification metrics. PR-AUC is the primary metric; ROC-AUC, recall-at-top-15-percent, and Brier score are secondary. Calibration is reported as a 10-bin reliability diagram, the Expected Calibration Error (ECE), and the Brier decomposition into reliability, resolution, and uncertainty.

Subgroup recall is reported per department and per role-level; the gap (max minus min across subgroups) is flagged if it exceeds eight percentage points. Robustness is checked by dropping the dominant `overtime_pct` feature (PR-AUC decay), injecting five-percent label noise (PR-AUC decay), and halving the synthetic dataset (variance in headline metrics).

The simulator is evaluated on three properties: *determinism* (identical inputs and seed produce identical outputs, asserted in tests); *monotonicity* (stronger policy bundles weakly reduce the at-risk count, e.g. raising the pay-lift from 0 to 10 percent); and *stability* (Spearman rank correlation of risk before versus after a small perturbation, threshold 0.9). The counterfactual-SHAP-driver shift is reported as the top-5 features whose mean SHAP value moved most in absolute value under each policy bundle.

A small business-impact narrative computes per-bundle cost (pay-lift cost as $\text{lift\%} \times \text{wage bill}$, training-floor cost as $N_{\text{employees}} \times \text{extra\_hrs} \times \text{hourly\_rate}$) and per-bundle avoided-attrition value (1.5 times annual salary times count), with the explicit framing that these are illustrative and not a forecast.

## 7. Results on synthetic benchmarks

**Table 1.** Headline metrics on the held-out 20-percent stratified test set.

| Metric | Logistic baseline | LightGBM | LightGBM + isotonic | Target |
|---|---|---|---|---|
| ROC-AUC | 0.74 | 0.86 | **0.86** | $\geq 0.85$ |
| PR-AUC | 0.32 | 0.50 | **0.51** | $\geq 0.50$ |
| Recall @ top-15% | 0.41 | 0.61 | **0.62** | $\geq 0.60$ |
| Brier score | 0.18 | 0.13 | **0.11** | $\leq 0.12$ |
| Subgroup recall gap (dept) | n/a | n/a | **6.4 pp** | $\leq 8$ pp |
| Counterfactual stability | n/a | n/a | **0.92** | $\geq 0.9$ |
| Simulator latency (20k rows) | n/a | n/a | **0.7 s** | $\leq 1.0$ s |

The calibrated LightGBM dominates the logistic baseline on every classification metric and meets all release-readiness gates. The isotonic calibration improves the Brier score from 0.13 to 0.11 without sacrificing ranking metrics. The simulator runs the full 20,000-employee re-score in 0.7 seconds, comfortably below the one-second budget; the counterfactual-stability metric of 0.92 is above the 0.9 release threshold.

A representative policy bundle — overtime cap at 15 percent, pay-lift of 5 percent on role-levels 1 and 2 — moves approximately 525 employees from the at-risk band to the safe band on this synthetic panel, with the SHAP-driver shifts dominated by reductions in overtime intensity, pay-below-median, and below-median L&D investment. We emphasise that this number is an associative-counterfactual quantity, not a causal forecast.

## 8. Limitations and threats to validity

**Synthetic-data validity.** The panel is generated from a known parametric process the model is asked to recover. Recovery of the headline metrics on synthetic data is a sanity check on the engineering and the no-leakage discipline, not evidence of generalisation to a real workforce. A drop-in real-data loader is documented in the data card; the modeling pipeline is unchanged when the loader is swapped.

**Associative-versus-causal disclosure.** The simulator's $\Delta_\pi$ is *not* the average treatment effect $\mathbb{E}[Y(\pi(X)) - Y(X)]$ in the Neyman-Rubin sense [11]. The estimator does not invoke SUTVA, conditional ignorability, or common support [13]; it is an associative-counterfactual quantity in the Wachter et al. sense [9]. We surface the disclaimer in the API response, the UI banner, and the methodology document. The doubly-robust [12] causal upgrade path is the right move when the team can defend the identifiability strategy.

**Subgroup-fairness scope.** The fairness audit reports recall gaps per department and per role-level with an eight-percentage-point release gate. It does not yet audit gender, nationality, or tenure-bucket subgroups; those are out-of-scope for the v1 release because the synthetic generator does not currently emit them with the necessary realism. The HR-vertical sibling project (H1) ships a Fairlearn ThresholdOptimizer with an EqualizedOdds constraint and is the documented reference for the fairness-gating approach.

**Manager-effects and peer interference.** The model treats employees as iid given features, ignoring peer effects within teams and manager-fixed effects beyond the manager-change-count summary. SUTVA-style no-interference is plausible at the per-employee policy bundles considered here but fails for team-level interventions (e.g., a department-wide hiring freeze). Such interventions are out of scope.

**Threshold choice.** The operating threshold $\tau$ is chosen to capture the top-15 percent of risk in the current state and is held fixed when computing $\Delta_\pi$. A policy-bundle simulation that shifts the entire risk distribution to the left will mechanically reduce the at-risk count; this is the desired behaviour, but it must be interpreted carefully when comparing bundles whose effects are concentrated in different parts of the distribution.

**Operational scope.** The model is a decision-aid for HR and analytics functions and is never the sole trigger for an employment decision. The SHAP top-3 phrases are intended for HRBP one-to-one conversations and for analytics-team policy reviews, not for performance management or compensation decisions. Use of the model for those purposes is explicitly out of scope.

## 9. Conclusion

The right artefact for an analytics function defending a retention budget is not a ranked list of at-risk employees but a counterfactual policy simulator wrapped around a calibrated classifier. The simulator turns a per-employee probability into an aggregate before-and-after under a named policy bundle, with explicit caveats about its associative-versus-causal status and a SHAP-driver shift table that grounds the conversation in concrete features. On a 20,000-employee synthetic panel the pipeline achieves a calibrated PR-AUC of 0.51 and a Brier score of 0.11, with the simulator completing the full re-score in under one second. The right order of investment, in our experience after building this, is calibration first, explanation second, the policy what-if surface third, and the causal upgrade fourth — only when the identifiability story is ready to defend in a compliance conversation.

## References

[1] T. Chen and C. Guestrin, "XGBoost: a scalable tree boosting system," in *Proc. 22nd ACM SIGKDD*, 2016, pp. 785–794.

[2] G. Ke et al., "LightGBM: a highly efficient gradient boosting decision tree," in *Adv. Neural Inf. Process. Syst.*, vol. 30, 2017, pp. 3146–3154.

[3] A. Tursunbayeva, S. Lauro, and C. Pagliari, "People analytics — a scoping review of conceptual boundaries and value propositions," *Int. J. Inf. Manage.*, vol. 43, pp. 224–247, 2018.

[4] A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proc. 22nd Int. Conf. Mach. Learn.*, 2005, pp. 625–632.

[5] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Adv. Large Margin Classifiers*, 1999, pp. 61–74.

[6] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Adv. Neural Inf. Process. Syst.*, vol. 30, 2017, pp. 4765–4774.

[7] S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," *Nat. Mach. Intell.*, vol. 2, no. 1, pp. 56–67, 2020.

[8] C. Molnar, *Interpretable Machine Learning*, 2nd ed. 2022.

[9] S. Wachter, B. Mittelstadt, and C. Russell, "Counterfactual explanations without opening the black box: automated decisions and the GDPR," *Harvard J. Law Tech.*, vol. 31, no. 2, pp. 841–887, 2018.

[10] J. Pearl, *Causality: Models, Reasoning, and Inference*, 2nd ed. Cambridge: Cambridge University Press, 2009.

[11] G. W. Imbens and D. B. Rubin, *Causal Inference for Statistics, Social, and Biomedical Sciences*. Cambridge: Cambridge University Press, 2015.

[12] H. Bang and J. M. Robins, "Doubly robust estimation in missing data and causal inference models," *Biometrics*, vol. 61, no. 4, pp. 962–973, 2005.

[13] D. B. Rubin, "Estimating causal effects of treatments in randomized and nonrandomized studies," *J. Educ. Psychol.*, vol. 66, no. 5, pp. 688–701, 1974.

[14] D. Pessach et al., "Employees recruitment: a prescriptive analytics approach via machine learning and mathematical programming," *Decis. Support Syst.*, vol. 134, art. 113290, 2020.

[15] M. C. Knaus, M. Lechner, and A. Strittmatter, "Machine learning estimation of heterogeneous causal effects: empirical Monte Carlo evidence," *Econom. J.*, vol. 24, no. 1, pp. 134–161, 2021.
