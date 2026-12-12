# Institutional AI Macro & Yield Forecasting Research Platform

Author: Bamidele Adedeji

## Architecture & Sprint 1-4 Modules
- **Data & PIT:** FRED/ALFRED vintage filtering (release_date <= as_of_date) & leakage detector.
- **Economics:** Nelson-Siegel yield curve, ACM term premium, Fisher real yield, macro regimes & transmission channels.
- **Models:** RandomWalk, ARIMA, VAR + Granger causality, Kalman State-Space, GJR-GARCH, Ridge & GBDT.
- **Validation & Portfolio:** Expanding-window walk-forward, Diebold-Mariano tests, Risk-Parity vol-targeting & stress testing.
- **Governance:** Experiment logger, permutation XAI, model registry & Streamlit app (app.py).