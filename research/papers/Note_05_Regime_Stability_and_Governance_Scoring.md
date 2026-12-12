# Institutional Research Note 05: Regime-Conditional Stability & Composite Model Governance Scoring

- **Author:** Bamidele Adedeji | **Modules:** `validation/regime_evaluation.py`, `governance/model_registry.py`

## 1. Composite Governance Confidence Score (0-100)
To provide Investment Committees with an immediate quantitative synthesis alongside granular diagnostics, each model receives a 0-100 Governance Confidence Score weighted across:
- **Point-in-Time Data Integrity (25 pts):** Strict `release_date <= as_of_date` audit compliance.
- **Uncertainty Calibration Accuracy (25 pts):** Proximity of empirical coverage to the 90% nominal target.
- **Relative Point-Forecast RMSE Efficiency (20 pts):** Out-of-sample accuracy ranking across challengers.
- **Statistical Significance vs. Random Walk (15 pts):** Diebold-Mariano significance strength.
- **Out-of-Sample Sample Depth & Stability (15 pts):** Adequate sample size and sub-period error consistency.

## 2. Regime-Conditional & Sub-Period Stability Audits
Decomposing RMSE and coverage across macro regimes and First-Half vs. Second-Half OOS windows prevents deploying models whose historical edge came from a single transient regime.
