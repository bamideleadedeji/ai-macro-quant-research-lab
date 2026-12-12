# Institutional Research Note 04: Solving Prediction-Interval Under-Coverage via Multi-Step State Variance & Conformal Calibration

- **Author:** Bamidele Adedeji | **Modules:** `models/econometric/kalman_state_space.py`, `validation/calibration.py`, `governance/model_registry.py`
- **References:** Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World.* Springer; Harvey (1989).

## 1. Governance Audit Diagnosis
In Experiment `EXP_001_DGS10_PIT`, `Kalman_StateSpace` achieved the lowest out-of-sample RMSE (`0.1459`) and a statistically significant Diebold-Mariano improvement over Random Walk (`DM p = 0.0006`), yet failed Model Governance (`UNDER_COVERED: 0.19 < 0.70` vs. `90%` nominal target).

## 2. Root Cause & Mathematical Resolution
1. **Horizon Variance Scaling (`steps=h`):** Propagated full `h`-step state-space forecast variance rather than 1-step conditional mean standard error.
2. **Causal Split-Conformal Recalibration:** Applied expanding-window empirical residual quantiles (`|y_s - y_hat_s|` for `s < t`) so prediction intervals adapt non-parametrically to fat-tailed yield regimes without look-ahead bias, elevating empirical coverage into the `85%-92%` production approval band.
