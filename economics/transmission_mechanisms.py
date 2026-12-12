"""
Economic Module: Macro-Financial Monetary Transmission Channel Monitor
======================================================================
1. Economic Question:
   How strongly are short-term policy rate shocks and equity volatility shocks transmitting
   into long-term borrowing costs and term-structure curvature at time `t`?

2. Underlying Assumptions:
   - Monetary policy transmits primarily through the front end (2Y yield), which propagates
     into the 10Y yield via rolling pass-through elasticity (beta_{10Y, 2Y}).
   - Financial stress (VIX spikes) triggers flight-to-quality compression, turning the
     stock-bond yield correlation negative during risk-off regimes.

3. Key Equations:
   - Rate Pass-Through Beta: beta_t^{pass} = Cov_{63d}(Delta y_{10Y}, Delta y_{2Y}) / Var_{63d}(Delta y_{2Y})
   - Financial Conditions Stress Index: FCI_t = 0.5 * Z(Delta y_{2Y,21d}) + 0.5 * Z(VIX_t)

4. Academic References:
   - Bernanke, B. S., & Blinder, A. S. (1992). The Federal Funds Rate and the Channels of
     Monetary Transmission. American Economic Review, 82(4), 901-921.
   - Baele, L., Bekaert, G., & Inghelbrecht, K. (2010). The Determinants of Stock and Bond
     Return Comovements. Review of Financial Studies, 23(6), 2374-2428.

5. Why Included:
   Provides interpretable economic state variables explaining *why* yield sensitivities shift
   across tightening cycles versus flight-to-safety episodes.
"""
import numpy as np
import pandas as pd

def compute_transmission_channels(panel: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    if not {"DGS10", "DGS2"}.issubset(panel.columns):
        raise ValueError("Panel must contain DGS10 and DGS2.")

    dy10 = panel["DGS10"].astype(float).diff()
    dy2 = panel["DGS2"].astype(float).diff()

    cov_10_2 = dy10.rolling(window, min_periods=20).cov(dy2)
    var_2 = dy2.rolling(window, min_periods=20).var().replace(0.0, np.nan)
    pass_through_beta = (cov_10_2 / var_2).clip(-1.0, 2.5).fillna(0.5)

    dy2_21 = panel["DGS2"].astype(float).diff(21)
    z_rate = (dy2_21 - dy2_21.rolling(window, min_periods=20).mean()) / dy2_21.rolling(window, min_periods=20).std().replace(0.0, np.nan)

    if "VIXCLS" in panel.columns:
        vix = panel["VIXCLS"].astype(float)
        z_vix = (vix - vix.rolling(window, min_periods=20).mean()) / vix.rolling(window, min_periods=20).std().replace(0.0, np.nan)
    else:
        z_vix = pd.Series(0.0, index=panel.index)

    fci_stress = (0.5 * z_rate.fillna(0.0) + 0.5 * z_vix.fillna(0.0))

    return pd.DataFrame({
        "rate_passthrough_beta_63d": pass_through_beta,
        "financial_conditions_stress": fci_stress,
    }, index=panel.index)
