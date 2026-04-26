# Data Sources — Employee Attrition Analytics

## Primary
| # | Source | Description | License |
|---|--------|-------------|---------|
| 1 | `src/attrition_analytics/data.py` | Synthetic 20k-employee workforce panel, seed=42 | MIT |

## Reference benchmarks (used to calibrate marginal effects, NOT joined into the dataset)
| Source | URL | Use |
|--------|-----|-----|
| IBM HR Analytics | https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset | Sanity-check feature directions |
| SHRM attrition cost | https://www.shrm.org/ | 1.5× salary replacement-cost rule |
| BLS JOLTS | https://www.bls.gov/jlt/ | Quits-rate base-rate context |

## How to reproduce
```bash
python -m attrition_analytics.data
# -> data/processed/workforce_panel.parquet
```

The generator is deterministic (seed = 42). Re-running yields byte-identical output.
