"""
Portfolio Module: Inverse-CRPS Ensemble Forecast Combination & Transaction-Cost Sensitivity
============================================================================================
1. Economic & Quantitative Purpose:
   Combines calibrated out-of-sample forecasts using inverse-CRPS / inverse-RMSE precision
   weights (Timmermann, 2006) and evaluates net Sharpe & return sensitivity across 0-20 bps
   execution friction to ensure portfolio alpha survives real trading costs.
"""
import numpy as np
import pandas as pd
from portfolio.transaction_costs import run_net_of_cost_backtest

def combine_forecasts_inverse_crps(
    oos_preds: dict[str, pd.DataFrame],
    leaderboard_df: pd.DataFrame,
    top_k: int = 4,
) -> pd.DataFrame:
    if leaderboard_df.empty:
        return pd.DataFrame()
    metric_col = "CRPS" if "CRPS" in leaderboard_df.columns and (leaderboard_df["CRPS"] > 0).any() else "RMSE"
    top_df = leaderboard_df.sort_values(metric_col).head(top_k)

    inv_scores = {}
    for _, r in top_df.iterrows():
        m = str(r["Model"])
        if m in oos_preds and not oos_preds[m].empty:
            val = max(float(r[metric_col]), 1e-6)
            inv_scores[m] = 1.0 / val

    if not inv_scores:
        return pd.DataFrame()
    tot_w = sum(inv_scores.values())
    weights = {m: v / tot_w for m, v in inv_scores.items()}

    ref = next(iter(oos_preds[m] for m in weights))
    ens = pd.DataFrame(0.0, index=ref.index, columns=["y_pred", "lower", "upper"])
    for m, w in weights.items():
        aligned = oos_preds[m].reindex(ref.index).ffill().bfill()
        for col in ["y_pred", "lower", "upper"]:
            ens[col] += w * aligned[col]
    return ens

def run_transaction_cost_sensitivity(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    bps_grid: list[float] = [0.0, 2.0, 5.0, 10.0, 20.0],
) -> pd.DataFrame:
    rows = []
    for bps in bps_grid:
        _, summ = run_net_of_cost_backtest(weights, asset_returns, cost_bps=bps)
        st_m = summ["strategy"]
        rows.append({
            "Cost_bps": bps,
            "Ann_Return_Pct": st_m["ann_return_pct"],
            "Sharpe_Ratio": st_m["sharpe"],
            "Sortino_Ratio": st_m["sortino"],
            "Max_DD_Pct": st_m["max_dd_pct"],
            "Avg_Daily_Turnover_Pct": summ["avg_daily_turnover_pct"],
        })
    return pd.DataFrame(rows)
