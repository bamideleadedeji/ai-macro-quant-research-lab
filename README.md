# Institutional AI Macro & Yield Forecasting Research Platform

**Architect:** Bamidele Adedeji | **Live App:** [Streamlit Cloud](https://streamlit.app) | **Tests:** 41/41 Passing

## Executive Summary
End-to-end institutional macro and yield research platform enforcing ALFRED point-in-time vintage rules (`release_date <= as_of_date`), fixed-income economic theory, 7-model walk-forward validation, Diebold-Mariano significance tests, risk-parity portfolio construction, permutation explainability, and model governance.

## Our Principles
- **Economic theory before ML**
- **Point-in-time data only**
- **Walk-forward validation only**
- **Reproducibility first**
- **Governance before deployment**
- **Economic value before promotion**

## Architecture & Modules
- **Data & PIT:** FRED/ALFRED ingestion, vintage filtering, causal features, SQLite store, leakage detector.
- **Economics:** Dynamic Nelson-Siegel yield curve, ACM term premium, Fisher real yield, macro regimes, transmission channels.
- **Models & Validation:** RandomWalk, ARIMA, VAR + Granger causality, Kalman State-Space, GJR-GARCH, Ridge, GBDT, Diebold-Mariano tests.
- **Portfolio & Governance:** Risk-parity volatility targeting, canonical macro stress testing, permutation XAI, SHA-256 experiment logger, model registry, `app.py`.

## Academic References
- Adrian, T., Crump, R. K., & Moench, E. (2013). *Pricing the Term Structure with Linear Regressions.* Journal of Financial Economics.
- Diebold, F. X., & Li, C. (2006). *Forecasting the Term Structure of Government Bond Yields.* Journal of Econometrics.
- Diebold, F. X., & Mariano, R. S. (1995). *Comparing Predictive Accuracy.* Journal of Business & Economic Statistics.
- Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter.* Cambridge University Press.
- Maillard, S., Roncalli, T., & Teiletche, J. (2010). *The Properties of Equally Weighted Risk Contribution Portfolios.* Journal of Portfolio Management.

## Quickstart
    pip install -r requirements.txt && pytest -v && streamlit run app.py

## Sprint 5 Additions
- **Diagnostics:** Mincer-Zarnowitz, Clark-West & Giacomini-White tests.
- **Portfolio & Notes:** Factor return attribution, 7 model cards & 3 research notes.

## Sprint 6 Additions
- **Uncertainty Calibration:** Multi-step Kalman state variance + causal split-conformal prediction intervals.
- **Multi-Horizon XAI & IC Governance:** 1d/5d/21d/63d feature importance, IC Pros/Cons/Recommendation rationale & Research Note 04.

## Sprint 7 Additions
- **Governance Confidence Score (0-100):** Composite scoring across PIT integrity, calibration, RMSE, DM significance & sample stability.
- **Regime & Stability Diagnostics:** Regime-conditional forecast performance, First-Half vs. Second-Half stability & Research Note 05.

## Sprint 8 Additions
- **Real ETF Market Repository:** Historical SPY/TLT/IEF/SHY/GLD returns, PIT integrity checks, Parquet cache & SHA-256 dataset fingerprinting.
- **Bayesian Posterior & CRPS:** BayesianRidgeModel, TVPModel, ForecastResult posterior distributions, CRPS scoring, Brinson attribution & Model Confidence Dashboard.

## Sprint 9 Additions
- **Data-Snooping & Governance:** Hansen's SPA Reality Check, Research vs. Production Winner separation, 7-pillar governance weights & Economic Interpretation memo.
- **Economic Value & Notes:** Inverse-CRPS forecast combination, 0-20 bps transaction-cost sensitivity curve & Research Notes 07-08.

## Sprint 10 Additions
- **IC Research Memorandum:** 4-bullet Executive Summary, formal IC Decision Checkboxes, Statistical-to-Economic Value bridge & auditable confidence score weights.
- **Portfolio & Philosophy:** Ulcer Index, Tracking Error, Information Ratio, Hit Ratio, Equal-Weight/Inverse-CRPS/BMA ensemble comparison & Research Philosophy.

## Sprint 11 Additions
- **Institutional Research Manual:** Permanent platform constitution (`research/INSTITUTIONAL_RESEARCH_MANUAL.md`) governing PIT data, validation, promotion & model retirement.
- **Auditability & Tail Risk:** KEY TAKEAWAYS box, Longitudinal Governance Record (Sprints 6-11), Experiment Provenance Metadata, 95% CVaR & Upside/Downside Capture Ratios.

## Sprint 12 Additions
- **Production Model Monitoring:** Post-deployment Coverage Drift, CRPS Drift, Forecast Bias, Prediction Drift & Population Stability Index (`PSI`) alerts.
- **Modular Governance & Typed Calibration:** `CalibrationResult` dataclass with NumPy docstrings & separated `GovernanceScorer`, `GovernanceDecisionEngine`, and `GovernanceReporter` classes.

## Visual Governance Pipeline

    Raw Data -> Point-in-Time Audit -> Feature Engineering -> Forecast Models -> Validation -> Governance -> Portfolio Construction -> Investment Committee -> Production

## Sprint 13 Additions
- **Macro Scenario & Rate-Shock Engine:** Simulates Fed +200 bps hikes, +3.0% inflation surges, +100 bps term-premium widening & yield-curve inversions (`economics/scenario_engine.py`).
- **Economic Depth & Bootstrap CIs:** 95% block-bootstrap confidence intervals on Sharpe/Return/MaxDD/IR, Statistical vs. Economic Significance bridge, Why Random Walk Wins, Institutional Limitations & Future Research Agenda.

## Edition v1.1 Additions
- **Economic Alpha vs. Implementation Attribution:** Separates Carry, Duration, and Macro Rotation from Transaction Costs, Cash Drag, and T+1 Execution Timing.
- **Regime Scorecard, Research Confidence & Appendices:** Cross-regime RMSE/Sharpe scorecard, 5-dimension Research Confidence Assessment, and Technical Appendices A-D.

## Edition v1.2 Additions
- **Forecast Change Attribution & Timeline:** Step-over-step decomposition of why today's yield forecast changed across macro drivers.
- **Searchable Experiment Registry & Whitepaper:** Interactive experiment archive (`experiments/experiment_logger.py`), historical crisis case studies (2020 COVID & 2022 Fed inflation shock), `B=1000` bootstrap CIs & SSRN-style whitepaper (`research/WHITEPAPER_INSTITUTIONAL_MACRO_LAB.md`).

## Edition v1.3 Additions
- **15-Second Institutional Scorecard & Evidence Matrix:** Executive IC brief, binary multi-criteria decision matrix & operational complexity trade-off table.
- **Research Maturity & Risk Register:** 7-level maturity scale (`L1 Prototype -> L7 Production Ready`), Why Kalman Wins RMSE vs. Random Walk Production rationale, Research Risk Register & Academic Benchmark Literature.

## Edition v1.4 Additions
- **Buy-Side Research Objective & Decision Tree:** Promotes explicit Research Objective, separates Research vs. Production Conclusions, adds Governance Decision Tree & explains why ML underperformed.
- **Macro Regime Fundamentals & Confidence Tiers:** Enriches Regime Scorecard with Avg 10Y Yield, Term Premium, Real Yield & Recession Probability, plus Confidence Score Tiers (`90-100` to `<70`) & Quantitative Longitudinal Trend.

## Edition v1.5 Additions
- **Research Quality Tiers & Model Lifecycle Inventory:** Renames confidence tiers to `Research_Quality_Tier` and classifies models into `Production Benchmark`, `Production Candidate`, `Research Candidate`, `Development Candidate`, and `Retired`.
- **Rebalance-Frequency Sensitivity:** Benchmarks `Daily (1d)`, `Weekly (5d)`, and `Monthly (21d)` rebalance schedules alongside `0-20 bps` transaction costs.

## Institutional Decision Flow

    Research Candidate -> Point-in-Time Audit [PASS?] -> Calibration Test [PASS?] -> DM Test [PASS?] -> Hansen SPA Reality Check [PASS?] -> Economic Value [PASS?] -> Production Approval

## Edition v1.6 Additions
- **Portfolio Utility & Why This Research Matters:** Quantifies duration-positioning utility, regime-conditional value & breakeven RMSE hurdle alongside MSE `Bias^2 + Variance + Noise` decomposition and 95% bootstrap RMSE-gain CIs.
- **Regulated Model Inventory & XAI Stability:** Adds Champion/Challenger roles, Quarterly review schedules, retirement triggers & First-Half vs. Second-Half feature importance stability.

## Edition v1.7 Additions
- **Scientific vs. Operational Governance Split:** Separates `Scientific_Score` (75 pts) from `Operational_Score` (25 pts) under `Governance Confidence Score`, adds `Winning_Model` to the Regime Scorecard, justifies the `>4.0%` breakeven RMSE hurdle & closes with `FINAL INVESTMENT COMMITTEE RECOMMENDATION`.

## Version 2.0 Phase 1 Additions
- **v1.7 Memorandum Baseline Freeze:** Locks `Scientific_Validation_Score` (75 pts), `Operational_Readiness_Score` (25 pts), Governance Score Taxonomy Glossary, Monte Carlo Breakeven Hurdle derivation, Model Governance Timeline & Appendix E.
- **Recursive Dynamic Model Averaging (DMA) & Causal PCA:** Implements Raftery et al. (2010) adaptive Bayesian model combination (`models/machine_learning/dynamic_model_averaging.py`) and strictly causal expanding-window Yield-Curve PCA + Macro Surprise Index (`economics/yield_curve.py`).

## Version 2.0 Phase 2 Additions
- **Live Recursive DMA & PCA Integration:** Evaluates `Recursive_DMA` directly on the walk-forward leaderboard with causal Yield-Curve PCA (`PC1?PC3`) and Macro Surprise features.
- **Rolling Diagnostics & PIT Histogram:** Adds rolling 25-day RMSE, empirical coverage, rolling DM t-statistics & Kolmogorov?Smirnov PIT uniformity histograms in `validation/monitoring.py` and `app.py`.
