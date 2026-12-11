# Research Hypothesis H001: Macro Term Structure & 10-Year Treasury Yield Predictability

- **Date:** 2026-12-11
- **Status:** Sprint 1 Data Specification Ready
- **Research Question:** Do point-in-time macro inflation surprises, labor momentum, and yield-curve slope/curvature factors improve out-of-sample 1-month (`21` trading day) forecasts of the US 10-Year Treasury Constant Maturity Yield (`DGS10`) relative to a Random Walk benchmark?
- **Economic Hypothesis:**
  1. **Monetary Policy & Inflation Expectations:** Positive real-time CPI momentum (`CPIAUCSL`) shifts the short end (`DGS2`) upward faster than the long end (`DGS10`), flattening the `T10Y2Y` term spread prior to long-end yield mean-reversion.
  2. **Flight-to-Quality Regime Nonlinearity:** During elevated equity implied volatility (`VIXCLS`), safe-haven Treasury demand compresses term premia even when inflation remains sticky?requiring regime-conditional or nonlinear models to outperform linear ARIMAX/VAR benchmarks.
- **Point-in-Time Vintage Rule:** Monthly macro releases (`CPIAUCSL`, `PAYEMS`, `INDPRO`) are subject to multi-month statistical revisions. Every training/backtest slice at date `t` must query `release_date <= t` via `AlfredPointInTimeEngine`.
