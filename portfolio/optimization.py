"""
Portfolio Module: Forecast Combination Comparison (Equal Weight, Inverse-CRPS, BMA) & Cost Sensitivity
====================================================================================================
"""
import numpy as np
import pandas as pd
from portfolio.transaction_costs import run_net_of_cost_backtest
from validation.calibration import evaluate_interval_calibration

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
            inv_scores[m] = 1.0 / max(float(r[metric_col]), 1e-6)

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

def compare_forecast_combinations(
    y_true: pd.Series,
    oos_preds: dict[str, pd.DataFrame],
    leaderboard_df: pd.DataFrame,
    top_k: int = 4,
) -> pd.DataFrame:
    """Compares Equal-Weight, Inverse-CRPS, and Softmax Bayesian Model Averaging (BMA)."""
    metric_col = "CRPS" if "CRPS" in leaderboard_df.columns and (leaderboard_df["CRPS"] > 0).any() else "RMSE"
    top_df = leaderboard_df.sort_values(metric_col).head(top_k)
    valid_models = [str(r["Model"]) for _, r in top_df.iterrows() if str(r["Model"]) in oos_preds and not oos_preds[str(r["Model"])].empty]
    if len(valid_models) < 2:
        return pd.DataFrame()

    losses = np.array([max(float(top_df[top_df["Model"] == m].iloc[0][metric_col]), 1e-6) for m in valid_models])
    w_eq = np.ones(len(valid_models)) / len(valid_models)
    w_inv = (1.0 / losses) / np.sum(1.0 / losses)
    scaled_l = -10.0 * (losses - np.min(losses))
    w_bma = np.exp(scaled_l) / np.sum(np.exp(scaled_l))

    ref = oos_preds[valid_models[0]]
    rows = []
    for scheme, weights in [("Equal_Weight_Ensemble", w_eq), ("Inverse_CRPS_Ensemble", w_inv), ("Bayesian_Model_Avg_BMA", w_bma)]:
        ens = pd.DataFrame(0.0, index=ref.index, columns=["y_pred", "lower", "upper"])
        for m, w in zip(valid_models, weights):
            al = oos_preds[m].reindex(ref.index).ffill().bfill()
            for col in ["y_pred", "lower", "upper"]:
                ens[col] += float(w) * al[col]
        cal = evaluate_interval_calibration(y_true, ens, nominal_coverage=0.90)
        rows.append({
            "Combination_Method": scheme,
            "Models_Included": len(valid_models),
            "RMSE": cal["rmse"],
            "MAE": cal["mae"],
            "CRPS": cal["crps"],
            "Coverage_90pct": cal["empirical_coverage"],
        })
    return pd.DataFrame(rows)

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

def run_rebalance_frequency_sensitivity(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Evaluate Daily (1d), Weekly (5d), and Monthly (21d) rebalance sensitivity."""
    rows = []
    for label, freq in [("Daily (1d)", 1), ("Weekly (5d)", 5), ("Monthly (21d)", 21)]:
        w_sub = weights.iloc[::freq].reindex(weights.index).ffill()
        _, summ = run_net_of_cost_backtest(w_sub, asset_returns, cost_bps=cost_bps)
        st_m = summ["strategy"]
        rows.append({
            "Rebalance_Schedule": label,
            "Ann_Return_Pct": st_m["ann_return_pct"],
            "Sharpe_Ratio": st_m["sharpe"],
            "Max_DD_Pct": st_m["max_dd_pct"],
            "Avg_Daily_Turnover_Pct": summ["avg_daily_turnover_pct"],
        })
    return pd.DataFrame(rows)

