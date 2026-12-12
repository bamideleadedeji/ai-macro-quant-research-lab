"""
Portfolio Module: Inverse-Volatility Risk Parity & Volatility-Targeted Risk Budgeting
======================================================================================
1. Economic Question:
   How should regime-tilted multi-asset weights be scaled so high-volatility assets (equities
   and long-duration bonds) do not dominate total portfolio variance during macro regime shifts?

2. Underlying Assumptions:
   - Asset return volatilities are persistent (volatility clustering), making trailing realized
     volatility an effective short-horizon risk forecast.
   - Scaling weights inversely to trailing volatility equalizes marginal risk contributions,
     while a volatility-targeting overlay caps ex-ante portfolio volatility near target_vol_pct.

3. Key Equations:
   - Inverse-Vol Tilted Weight: w_i^{RP} = (w_i^{base} / sigma_{i,t}) / sum_j (w_j^{base} / sigma_{j,t})
   - Vol-Target Leverage Cap:   k_t = min(max_leverage, sigma_{target} / sigma_{port,t})

4. Academic References:
   - Maillard, S., Roncalli, T., & Teiletche, J. (2010). The Properties of Equally Weighted Risk
     Contribution Portfolios. Journal of Portfolio Management, 36(4), 60-70.
   - Moreira, A., & Muir, T. (2017). Volatility-Managed Portfolios. Journal of Finance, 72(4), 1611-1644.

5. Why Included:
   Transforms raw regime weights into institutional risk-budgeted allocations with controlled
   tail drawdown during bond-equity correlation spikes.
"""
import numpy as np
import pandas as pd

def apply_risk_parity_vol_target(
    base_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    lookback: int = 21,
    target_ann_vol: float = 0.08,
    max_gross_exposure: float = 1.0,
) -> pd.DataFrame:
    common = base_weights.index.intersection(asset_returns.index)
    W = base_weights.loc[common].copy()
    R = asset_returns.loc[common, W.columns].fillna(0.0)

    rolling_vol = R.rolling(lookback, min_periods=10).std(ddof=1) * np.sqrt(252)
    rolling_vol = rolling_vol.bfill().replace(0.0, 0.08).clip(lower=0.02, upper=0.80)

    inv_vol_raw = W / rolling_vol
    row_sums = inv_vol_raw.sum(axis=1).replace(0.0, 1.0)
    rp_weights = inv_vol_raw.div(row_sums, axis=0)

    # Portfolio ex-ante vol scaling (capped at max_gross_exposure for unlevered cash account)
    port_vol_est = (rp_weights * rolling_vol).sum(axis=1).replace(0.0, target_ann_vol)
    scalar = (float(target_ann_vol) / port_vol_est).clip(lower=0.25, upper=float(max_gross_exposure))
    scaled = rp_weights.mul(scalar, axis=0)
    if "SHY" in scaled.columns:
        residual_cash = (1.0 - scaled.sum(axis=1)).clip(lower=0.0)
        scaled["SHY"] = scaled["SHY"] + residual_cash
    return scaled
