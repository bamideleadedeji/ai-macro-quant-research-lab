# Institutional Research Note 06: Bayesian Posterior Predictive Uncertainty, Conformal Calibration & Real ETF Risk-Parity Attribution

- **Author:** Bamidele Adedeji | **Modules:** `data/ingestion/market_repository.py`, `models/econometric/bayesian_tvp.py`, `portfolio/attribution.py`

## 1. Motivation
Point forecasts alone cannot govern fixed-income or multi-asset risk budgets because macro predictors exhibit collinearity and time-varying noise. Combining analytical Bayesian posterior predictive distributions with real historical ETF total returns grounds both uncertainty quantification and portfolio P&L attribution in verifiable market history.

## 2. Bayesian Regression & Time-Varying Parameters (TVP)
`BayesianRidgeModel` infers automatic L2 precision priors over correlated curve and macro predictors, while `TVPModel` applies exponential forgetting weights (`lambda = 0.992`) to adapt parameter posteriors across monetary tightening and easing cycles.

## 3. Posterior Predictive Variance
For any test feature vector `x_*`, predictive variance combines observation noise and parameter covariance: `sigma_*^2 = sigma_y^2 + x_*^T S_N x_*`, exposed cleanly through the `ForecastResult` dataclass (`mean`, `std`, `lower90`, `upper90`, `lower95`, `upper95`).

## 4. Conformal Prediction Integration
Expanding split-conformal calibration adjusts empirical residual quantiles non-parametrically on top of parametric intervals, protecting coverage against fat-tailed Treasury yield shocks.

## 5. Interval Calibration & Continuous Ranked Probability Score (CRPS)
Beyond point RMSE and MAE, every challenger is scored on `Coverage_90pct`, `Calib_Error`, and closed-form Gaussian `CRPS` (Gneiting & Raftery, 2007), rewarding sharp yet well-calibrated predictive densities.

## 6. Multi-Asset ETF Universe & SHA-256 Data Provenance
`market_repository.py` ingests adjusted total returns for `SPY`, `TLT`, `IEF`, `SHY`, and `GLD`, enforces 6 point-in-time integrity checks, caches deterministic Parquet snapshots (`market_cache.parquet`), and logs a cryptographic SHA-256 dataset fingerprint.

## 7. Risk-Parity & Volatility-Targeted Portfolio Construction
Validated macro regime tilts pass through Inverse-Volatility Risk Parity (`8%` target volatility) with causal `T+1` execution and turnover transaction costs.

## 8. Additive & Brinson Performance Attribution
Strategy returns reconcile additively into `Carry`, `Duration`, `Regime Rotation`, and `Cost Drag`, complemented by Brinson `Allocation`, `Selection`, and `Interaction` effects against a static `60/40` benchmark.

## 9. Robustness Checks
Sub-period stability diagnostics, regime-conditional RMSE breakdowns, and 4 canonical macro stress shocks verify resilience across inflation and liquidity crises.

## 10. Future Research
Future extensions will explore Hierarchical Bayesian Dynamic Linear Models (DLMs) and real-time macro nowcasting releases.
