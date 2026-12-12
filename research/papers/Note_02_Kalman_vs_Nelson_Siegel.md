# Institutional Research Note 02: Comparing Kalman State-Space Models and Dynamic Nelson-Siegel

- **Author:** Bamidele Adedeji | **Modules:** `economics/yield_curve.py`, `models/econometric/kalman_state_space.py`
- **References:** Diebold & Li (2006), *Journal of Econometrics*; Harvey (1989), *Cambridge University Press*.

## 1. Cross-Sectional Factor Extraction vs. Temporal Latent Filtering
- **Dynamic Nelson-Siegel (`yield_curve.py`):** Fits cross-sectional OLS across maturities (`3M` to `30Y`) on each date `t` to extract **Level (`beta_0`)**, **Slope (`beta_1`)**, and **Curvature (`beta_2`)** using decay parameter `lambda = 0.0609`.
- **Kalman Filter Local Linear Trend (`kalman_state_space.py`):** Estimates a univariate unobserved equilibrium yield level (`mu_t`) and stochastic drift (`beta_t`) recursively over time, filtering daily microstructure noise while adapting prediction-interval variance to state uncertainty.

## 2. Complementary Roles in the Research Platform
Nelson-Siegel captures cross-curve shape distortions (steepening vs. butterfly twists) as causal predictors, whereas the Kalman State-Space model acts as an adaptive time-series benchmark against `ARIMA` and `VAR`.
