# Institutional AI Macro & Yield Forecasting Research Platform

**Author:** Bamidele Adedeji ? Principal Consultant, Bamidele & Associates

## Institutional Research Principles

1. **No look-ahead bias.** All historical datasets must enforce strict `release_date <= as_of_date` point-in-time vintage filtering.
2. **Every experiment must be reproducible.** Fixed random seeds, deterministic configuration files, and versioned data snapshots are mandatory.
3. **Economic intuition precedes machine learning.** Stylized macro facts and formal hypotheses are documented in `research/hypotheses/` before model training.
4. **Simple models must be benchmarked before complex ones.** Random Walk, ARIMA, VAR, Nelson-Siegel, and GJR-GARCH establish the hurdle rate for ML/DL challengers.
5. **Validation precedes optimization.** Walk-forward out-of-sample testing, Diebold-Mariano significance tests, and interval calibration precede portfolio construction.
6. **Portfolio decisions require statistically validated forecasts.** Unvalidated predictions never drive capital allocation.
7. **Every result must be explainable.** Feature attribution, SHAP diagnostics, and economic regime decomposition accompany every model output.
8. **Every experiment must leave an audit trail.** Immutable experiment logs and model governance registries track every run from hypothesis to approval.

---

## Sprint 1 Status: Point-in-Time Data & Leakage-Free Foundation (`COMPLETE`)

- `config/`: Reproducible YAML specifications (`experiment.yaml`, `assets.yaml`, `model_params.yaml`).
- `research/`: Dedicated non-code archive (`hypotheses/`, `notebooks/`, `papers/`, `literature/`, `references/`).
- `data/ingestion/`: Zero-API-key FRED/ALFRED and US Treasury yield ingestion clients.
- `data/point_in_time/alfred_engine.py`: Vintage-aware point-in-time engine enforcing `release_date <= as_of_date`.
- `data/cleaning/` & `data/feature_engineering/`: Strictly causal backward-looking macro transformations.
- `data/storage/pit_store.py`: Deterministic SQLite point-in-time vintage store.
- `validation/leakage_detector.py`: Automated look-ahead & vintage-violation audit suite.
- `tests/test_sprint1_pit_pipeline.py`: Verified unit tests proving zero look-ahead leakage.
