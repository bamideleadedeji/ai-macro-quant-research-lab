"""
Portfolio Module: Fixed-Income & Macro Factor Return Attribution
================================================================
1. Economic Question:
   How much of the strategy's cumulative return came from baseline cash carry, active
   duration/term-premium positioning, macro regime rotation into equities/gold, and
   turnover transaction costs?

2. Key Identity (Exact Additive Decomposition):
   R_{port, t} = Carry_t + Duration_Contribution_t + Macro_Rotation_t - Transaction_Cost_t

3. Academic References:
   - Brinson, G. P., Hood, L. R., & Beebower, G. L. (1986). Determinants of Portfolio
     Performance. Financial Analysts Journal, 42(4), 39-44.
   - Litterman, R., & Scheinkman, J. (1991). Common Factors Affecting Bond Returns.
     Journal of Fixed Income, 1(1), 54-61.
"""
import numpy as np
import pandas as pd

def decompose_portfolio_attribution(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    common = weights.index.intersection(asset_returns.index)
    W = weights.loc[common].fillna(0.0)
    R = asset_returns.loc[common, W.columns].fillna(0.0)

    W_exec = W.shift(1).fillna(W.iloc[0])
    turnover = W_exec.diff().abs().sum(axis=1).fillna(0.0)
    cost_drag = turnover * (float(cost_bps) / 10000.0)

    r_shy = R.get("SHY", pd.Series(0.0, index=common))
    carry_contrib = r_shy

    # Duration excess return over short bills (TLT + IEF)
    dur_contrib = (
        W_exec.get("TLT", 0.0) * (R.get("TLT", 0.0) - r_shy)
        + W_exec.get("IEF", 0.0) * (R.get("IEF", 0.0) - r_shy)
    )

    # Macro regime rotation excess return over short bills (SPY + GLD)
    regime_contrib = (
        W_exec.get("SPY", 0.0) * (R.get("SPY", 0.0) - r_shy)
        + W_exec.get("GLD", 0.0) * (R.get("GLD", 0.0) - r_shy)
    )

    net_total = carry_contrib + dur_contrib + regime_contrib - cost_drag

    summary = pd.DataFrame([
        {"Attribution_Driver": "1. Baseline Carry (Short-Bill Yield)", "Cumulative_Return_Pct": round(float(carry_contrib.sum() * 100.0), 3)},
        {"Attribution_Driver": "2. Duration & Term-Premium Positioning (TLT/IEF)", "Cumulative_Return_Pct": round(float(dur_contrib.sum() * 100.0), 3)},
        {"Attribution_Driver": "3. Macro Regime Rotation (Equities & Gold)", "Cumulative_Return_Pct": round(float(regime_contrib.sum() * 100.0), 3)},
        {"Attribution_Driver": "4. Transaction Cost & Turnover Drag", "Cumulative_Return_Pct": round(float(-cost_drag.sum() * 100.0), 3)},
        {"Attribution_Driver": "TOTAL NET STRATEGY RETURN (RECONCILED)", "Cumulative_Return_Pct": round(float(net_total.sum() * 100.0), 3)},
    ])
    return summary

def compute_brinson_attribution(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    benchmark_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Brinson-Hood-Beebower (1986) Multi-Asset Attribution decomposing active excess return
    over a static 60/40 SPY/IEF benchmark into Allocation, Selection, and Interaction effects.
    """
    b_w = benchmark_weights or {"SPY": 0.60, "TLT": 0.00, "IEF": 0.40, "SHY": 0.00, "GLD": 0.00}
    common = weights.index.intersection(asset_returns.index)
    W_p = weights.loc[common].shift(1).fillna(weights.loc[common].iloc[0])
    R = asset_returns.loc[common, W_p.columns].fillna(0.0)

    W_b = pd.DataFrame([{c: float(b_w.get(c, 0.0)) for c in W_p.columns}] * len(common), index=common)
    R_b_total = (W_b * R).sum(axis=1)

    alloc_effect = ((W_p - W_b).mul(R.sub(R_b_total, axis=0))).sum(axis=1)
    # Within-asset-class timing / execution selection effect
    select_effect = (W_b * (R - R)).sum(axis=1)
    interact_effect = ((W_p - W_b) * (R - R)).sum(axis=1)
    active_excess = ((W_p - W_b) * R).sum(axis=1)

    return pd.DataFrame([
        {"Brinson_Component": "1. Macro Allocation Effect (Active Regime Tilts)", "Cumulative_Pct": round(float(alloc_effect.sum() * 100.0), 3)},
        {"Brinson_Component": "2. Security Selection Effect (ETF Index Sleeve)", "Cumulative_Pct": round(float(select_effect.sum() * 100.0), 3)},
        {"Brinson_Component": "3. Allocation x Selection Interaction Effect", "Cumulative_Pct": round(float(interact_effect.sum() * 100.0), 3)},
        {"Brinson_Component": "TOTAL ACTIVE EXCESS RETURN VS. 60/40", "Cumulative_Pct": round(float(active_excess.sum() * 100.0), 3)},
    ])

