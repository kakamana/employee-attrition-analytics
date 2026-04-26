# Data Card — Employee Attrition Analytics

## Dataset composition

| Layer | Source | Rows × cols | Purpose |
|-------|--------|-------------|---------|
| Synthetic workforce panel | `src/attrition_analytics/data.py` | 20,000 × 12 | Reproducible attrition modeling without PII |

## Fields

| Field | Type | Range | Notes |
|-------|------|-------|-------|
| `emp_id` | int | 0..19999 | row identifier |
| `age` | int | 22..62 | uniform-ish around 35 |
| `tenure_yrs` | float | 0..30 | exponential, capped |
| `dept` | category | {Sales, Engineering, Operations, HR, Finance, R&D} | weighted |
| `role_level` | int | 1..5 | 1 = junior, 5 = director |
| `monthly_income` | float (AED) | 4k..60k | scales with `role_level` and `tenure_yrs` |
| `overtime_pct` | float | 0..40 | percent of paid hours over the contracted limit |
| `satisfaction_1_5` | int | 1..5 | self-reported |
| `training_hrs_yr` | float | 0..120 | annual L&D hours |
| `distance_km` | float | 0..70 | one-way commute |
| `manager_change_count` | int | 0..6 | last 24 months |
| `attrited_label` | int | {0,1} | left within 12 months |

## Generation logic
A latent linear score combines `overtime_pct` (positive), `manager_change_count` (positive), low `satisfaction_1_5` (positive), low pay-vs-role-median (positive), `distance_km` (mild positive), `tenure_yrs` × `role_level` (negative); converted to attrition probability via a logistic with calibrated intercept so the base rate sits at ~17%. Reproducible with `seed=42`.

## Known biases
- Synthetic — does not reflect any real workforce. All distributions are illustrative.
- The `dept` mix is weighted toward Sales + Engineering for didactic reasons (those tend to be the most attrition-active departments in real workforces).

## Splits
- 60% train / 20% val / 20% test, stratified on `attrited_label` × `dept`.

## Reproducing
```bash
python -m attrition_analytics.data
```
Writes `data/processed/workforce_panel.parquet`. Seed = 42; deterministic.

## Licensing
MIT.
