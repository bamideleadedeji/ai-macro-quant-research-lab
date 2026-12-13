# Institutional Quantitative Research Manual (Platform Constitution)

**Platform:** Institutional AI Macro & Yield Forecasting Research Platform  
**Principal Architect:** Bamidele Adedeji  
**Status:** Permanent Governance & Methodology Standard (Applies to All Experiments)

---

## 1. Core Organizing Principle
> **Economic theory guides model development. Statistical evidence validates models. Governance determines deployment.**

---

## 2. Data Standards & Point-in-Time (PIT) Policy
- **Strict Vintage Causality:** Every historical feature query enforces `release_date <= as_of_date` via `AlfredPointInTimeEngine` and automated prefix-invariance leakage audits (`validation/leakage_detector.py`).
- **Dual-Vendor Market Provenance:** Multi-asset ETF return histories (`SPY`, `TLT`, `IEF`, `SHY`, `GLD`) cross-validate Yahoo Finance and Stooq adjusted closes, persist typed Parquet snapshots (`market_cache.parquet`), and record cryptographic SHA-256 dataset checksums.

---

## 3. Validation & Data-Snooping Framework
- **Walk-Forward Only:** All models are evaluated strictly out-of-sample using expanding-window walk-forward validation with horizon-separated training cutoffs (`min_train_size >= 252`).
- **Triangulated Statistical Testing:** Challengers are evaluated against the martingale Random Walk benchmark using Harvey-Leybourne-Newbold **Diebold-Mariano** tests, **Mincer-Zarnowitz** unbiasedness regressions, **Clark-West** nested tests, **Giacomini-White** conditional tests, and **Hansen's Superior Predictive Ability (SPA)** bootstrap Reality Check.
- **Probabilistic Calibration:** Predictive densities are calibrated via causal split-conformal residual quantiles and scored with closed-form Gaussian **CRPS**.

---

## 4. Auditable 7-Pillar Governance Confidence Formula (0-100)
Every model receives a transparent, deterministic Governance Confidence Score:
- **20% Point-in-Time Integrity:** Zero look-ahead violations verified.
- **20% Uncertainty Calibration:** Proximity of empirical coverage to the 90% nominal target.
- **15% Relative Point Accuracy:** Out-of-sample RMSE ranking across challengers.
- **15% Statistical Edge (DM):** Diebold-Mariano significance strength vs. Random Walk.
- **10% Sample & Sub-Period Stability:** Adequate OOS sample depth and First-Half vs. Second-Half consistency.
- **10% Economic Interpretability:** Documented economic hypothesis, assumptions, and failure modes.
- **10% Production Readiness:** Combined compliance across PIT, calibration, and sample size gates.

---

## 5. Research-to-Production Promotion & Model Retirement Policy
- **Research Winner vs. Production Winner:** Achieving the lowest OOS RMSE designates a model as the *Research Winner* only. Promotion to *Production Winner* requires passing PIT integrity, >=75% interval coverage, and statistical superiority over the production benchmark.
- **Model Retirement Policy:** Any production model whose rolling 63-day empirical coverage falls below 70% or whose RMSE drifts >35% across sub-periods is automatically demoted to `CONDITIONAL_APPROVAL` or `REJECTED_FOR_PRODUCTION` pending recalibration.

---

## 6. Reproducibility & Documentation Standards
- Every research run logs its **Git Commit Hash**, **Dataset SHA-256 Checksum**, **Python Runtime Version**, **Random Seed**, and **Model Registry Version**, accompanied by numbered technical notes in `research/papers/`.
