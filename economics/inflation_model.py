"""
Economic Module: Fisher Real Yield & Phillips-Curve Inflation Momentum Engine
=============================================================================
1. Economic Question:
   Are nominal Treasury yield movements driven by real interest rate tightening or shifting
   inflation expectations, and how does labor/activity momentum transmit into inflation pressure?

2. Underlying Assumptions:
   - The Fisher identity decomposes nominal yields into ex-ante real yields plus expected inflation:
     i_t = r_t^{real} + E_t[pi_{t+1}].
   - When point-in-time CPI vintages are available, causal trailing inflation momentum proxies
     near-term inflation expectations; when only daily curve data is queried, curve-implied
     inflation pressure is extracted from short-end slope dynamics.

3. Key Equations:
   - Fisher Decomposition: r_t^{real} = y_t^{(10)} - pi_t^e
   - Phillips Momentum:    Delta pi_t^e = alpha + beta_1 * Slack_t + beta_2 * pi_{t-1} + eps_t

4. Academic References:
   - Fisher, I. (1930). The Theory of Interest. Macmillan.
   - Stock, J. H., & Watson, M. W. (1999). Forecasting Inflation. Journal of Monetary
     Economics, 44(2), 293-335.

5. Why Included:
   Distinguishes real-rate tightening (which compresses equity valuation multiples) from nominal
   inflation pass-through (which favors real assets such as Gold and short-duration bills).
"""
import numpy as np
import pandas as pd

def compute_fisher_real_yield_and_inflation(features_df: pd.DataFrame) -> pd.DataFrame:
    if "dgs10_level" not in features_df.columns:
        raise ValueError("features_df must contain 'dgs10_level'.")

    y10 = features_df["dgs10_level"].astype(float)
    if "cpi_yoy_pct" in features_df.columns and features_df["cpi_yoy_pct"].notna().sum() > 10:
        pi_exp = features_df["cpi_yoy_pct"].ffill().fillna(2.2)
        source_tag = "ALFRED_CPI_YoY"
    else:
        # Causal curve-implied inflation expectation proxy anchored at 2.2% Fed target + slope/level drift
        slope = features_df.get("term_spread_10y2y", pd.Series(0.0, index=features_df.index)).fillna(0.0)
        pi_exp = (2.20 + 0.35 * (y10 - y10.expanding(min_periods=20).mean().fillna(y10)) + 0.25 * slope).clip(0.5, 9.0)
        source_tag = "CURVE_IMPLIED_PROXY"

    real_yield_10y = y10 - pi_exp
    out = pd.DataFrame({
        "nominal_yield_10y": y10,
        "expected_inflation_pct": pi_exp,
        "fisher_real_yield_10y": real_yield_10y,
        "inflation_source": source_tag,
    }, index=features_df.index)
    return out
