# Institutional Research Note 03: Forecast Evaluation & Portfolio Attribution under Macroeconomic Regimes

- **Author:** Bamidele Adedeji | **Modules:** `validation/forecast_diagnostics.py`, `portfolio/attribution.py`
- **References:** Mincer & Zarnowitz (1969); Clark & West (2007); Giacomini & White (2006); Brinson, Hood & Beebower (1986).

## 1. Beyond Point RMSE: Institutional Diagnostic Triangulation
Evaluating macro challengers solely on RMSE is insufficient when competing models nest a Random Walk or vary in accuracy across volatility regimes:
1. **Mincer-Zarnowitz Regression:** Tests unbiasedness and informational efficiency (`H0: alpha = 0, beta = 1`) with HC3 heteroskedasticity-robust standard errors.
2. **Clark-West (2007) Nested Test:** Adjusts MSPE differentials for finite-sample parameter estimation noise when testing macro models against a martingale Random Walk.
3. **Giacomini-White (2006) Conditional Test:** Evaluates whether relative predictive accuracy shifts conditionally across macro regimes.

## 2. Additive Return Attribution
Every backtested allocation reconciles net strategy return into **Baseline Carry**, **Duration Tilt**, **Macro Regime Rotation**, and **Transaction Cost Drag**, ensuring transparent investment-committee accountability.
