# Institutional Research Philosophy

**Laboratory:** AI Macro & Yield Forecasting Research Platform  
**Principal Architect:** Bamidele Adedeji

1. **Economic Theory Before Machine Learning:** Structural fixed-income mechanics (Nelson-Siegel term structure, ACM term premia, Fisher real yields, and monetary transmission) precede statistical modeling.
2. **Point-in-Time Data Only:** Historical experiments enforce strict `release_date <= as_of_date` vintage rules and automated look-ahead leakage audits.
3. **Walk-Forward Validation Only:** Out-of-sample evaluation uses causal expanding windows with horizon-separated training cutoffs?never shuffled cross-validation.
4. **Statistical Significance Before Deployment:** Challengers must prove superiority over martingale benchmarks under Diebold-Mariano, Clark-West, and Hansen's SPA data-snooping tests.
5. **Economic Value Before Production:** Lower point RMSE does not justify capital allocation unless net-of-cost risk-adjusted portfolio metrics improve.
6. **Model Governance Before Automation:** Every model passes an auditable 7-pillar governance scorecard separating the *Research Winner* from the *Production Winner*.
7. **Every Experiment Reproducible:** Deterministic random seeds, Parquet caches, and SHA-256 dataset fingerprints guarantee full auditability.
