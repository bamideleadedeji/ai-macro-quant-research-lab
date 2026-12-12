# Institutional Research Note 01: Estimating the Term Premium with the ACM Framework

- **Author:** Bamidele Adedeji | **Module:** `economics/term_premium.py`
- **Reference:** Adrian, T., Crump, R. K., & Moench, E. (2013). *Pricing the Term Structure with Linear Regressions.* Journal of Financial Economics.

## 1. Research Objective
Long-term Treasury yields combine two economically distinct forces: the market's expectation of future short-term policy rates and the bond term premium demanded for bearing duration risk. Trading yield levels without separating these components conflates growth-driven tightening with fiscal or inflation risk-premium shocks.

## 2. Structural Decomposition
Under the affine term-structure identity, the 10-year yield decomposes into an Expectations Hypothesis path anchored by mean-reverting short rates and a residual term premium:
- **Expectations Component:** `y_t^{EH} = r_bar + phi_weight * (r_{2Y,t} - r_bar)`
- **Implied Term Premium:** `TP_t = y_{10Y,t} - y_t^{EH}`

## 3. Empirical & Portfolio Implications
When `TP_t` rises sharply (`Z-score > +1.5`), duration exposure (`TLT`, `IEF`) carries uncompensated inflation/supply risk, triggering a defensive shift toward short-duration bills (`SHY`) and real assets (`GLD`).
