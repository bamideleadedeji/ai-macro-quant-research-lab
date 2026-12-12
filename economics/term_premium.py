"""
Economic Module: Affine Term Premium Decomposition (ACM-Inspired Expectations vs. Risk Premium)
===============================================================================================
1. Economic Question:
   How much of a movement in the 10-Year US Treasury yield reflects changing expectations of
   future short-term policy rates versus compensation investors demand for bearing duration risk?

2. Underlying Assumptions:
   - Long-term yields equal the average expected short rate over the bond's life plus a time-varying
     bond risk (term) premium: y_t^(n) = (1/n) * sum_{i=0}^{n-1} E_t[r_{t+i}] + TP_t^(n).
   - Expected future short rates follow a mean-reverting Ornstein-Uhlenbeck / AR(1) process anchored
     to the current policy proxy (DGS2 / DGS3MO) and long-run neutral rate anchor.
   - Curve slope (T10Y2Y) and realized yield volatility proxy time-varying price of duration risk.

3. Key Equations:
   - Expected Short-Rate Path: E_t[r_{t+k}] = r_bar + phi^k * (r_t - r_bar)
   - Expectations Yield:       y_t^{EH} = r_bar + (r_t - r_bar) * ((1 - phi^H) / (H * (1 - phi)))
   - Implied Term Premium:     TP_t = y_t^{(10)} - y_t^{EH}

4. Academic References:
   - Adrian, T., Crump, R. K., & Moench, E. (2013). Pricing the Term Structure with Linear
     Regressions. Journal of Financial Economics, 110(1), 110-138.
   - Campbell, J. Y., & Shiller, R. J. (1991). Yield Spreads and Interest Rate Movements: A Bird's
     Eye View. Review of Economic Studies, 58(3), 495-514.

5. Why Included:
   Rising 10Y yields driven by rising term premia (fiscal/inflation uncertainty) require defensive
   duration hedging, whereas rising yields driven purely by expected growth carry different equity
   implications. Separating the two prevents naive yield-level trading.
"""
import numpy as np
import pandas as pd

def decompose_term_premium(
    panel: pd.DataFrame,
    long_col: str = "DGS10",
    short_col: str = "DGS2",
    persistence_phi: float = 0.96,
    horizon_quarters: int = 40,
) -> pd.DataFrame:
    if long_col not in panel.columns or short_col not in panel.columns:
        raise ValueError(f"Panel must contain {long_col} and {short_col} for term premium decomposition.")

    y10 = panel[long_col].astype(float)
    r_short = panel[short_col].astype(float)
    # Expanding causal long-run neutral rate anchor (no look-ahead)
    r_bar = r_short.expanding(min_periods=20).mean().fillna(r_short)

    phi = float(np.clip(persistence_phi, 0.50, 0.995))
    H = max(4, int(horizon_quarters))
    weight_short = (1.0 - (phi ** H)) / (H * (1.0 - phi))

    expected_rate_component = r_bar + weight_short * (r_short - r_bar)
    term_premium = y10 - expected_rate_component

    out = pd.DataFrame({
        "yield_10y": y10,
        "expected_short_rate_path": expected_rate_component,
        "acm_term_premium": term_premium,
        "term_premium_zscore_63d": (
            (term_premium - term_premium.rolling(63, min_periods=20).mean())
            / term_premium.rolling(63, min_periods=20).std().replace(0.0, np.nan)
        ),
    }, index=panel.index)
    return out
