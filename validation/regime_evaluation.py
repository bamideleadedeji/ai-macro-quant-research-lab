"""
Validation Module: Regime-Conditional Performance, Comparative Scorecard & Sub-Period Stability
=============================================================================================
Evaluates whether out-of-sample forecast accuracy, interval calibration, and portfolio Sharpe
remain robust across distinct macroeconomic regimes and across early vs. late sub-periods.
"""
import numpy as np
import pandas as pd

def evaluate_regime_conditional_performance(
    y_true: pd.Series,
    oos_preds: dict[str, pd.DataFrame],
    regimes: pd.Series,
) -> pd.DataFrame:
    rows = []
    for m_name, pdf in oos_preds.items():
        if pdf.empty:
            continue
        df = pd.DataFrame({
            "y": y_true,
            "pred": pdf["y_pred"],
            "lower": pdf["lower"],
            "upper": pdf["upper"],
            "regime": regimes,
        }).dropna()
        for reg, grp in df.groupby("regime"):
            if len(grp) < 3:
                continue
            rmse = float(np.sqrt(np.mean((grp["y"] - grp["pred"]) ** 2)))
            cov = float(((grp["y"] >= grp["lower"]) & (grp["y"] <= grp["upper"])).mean())
            rows.append({
                "Model": m_name,
                "Macro_Regime": str(reg),
                "Samples": len(grp),
                "RMSE": round(rmse, 4),
                "Coverage_90pct": round(cov, 4),
            })
    return pd.DataFrame(rows)

def build_regime_comparative_scorecard(
    y_true: pd.Series,
    oos_preds: dict[str, pd.DataFrame],
    regimes: pd.Series,
    strategy_returns: pd.Series | None = None,
    macro_context: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Builds a cross-regime matrix comparing RandomWalk RMSE, Kalman_StateSpace RMSE,
    Bayesian_Ridge RMSE, Strategy Sharpe & macro fundamentals across observed regimes.
    """
    base = pd.DataFrame({"y": y_true, "regime": regimes}).dropna()
    if base.empty:
        return pd.DataFrame()

    rows = []
    for reg, grp in base.groupby("regime"):
        idx = grp.index
        if len(idx) < 3:
            continue

        def _rmse_for(m_name: str) -> float | None:
            pdf = oos_preds.get(m_name, pd.DataFrame())
            if pdf.empty:
                return None
            al = pd.DataFrame({"y": grp["y"], "p": pdf["y_pred"]}).dropna()
            if al.empty:
                return None
            return round(float(np.sqrt(np.mean((al["y"] - al["p"]) ** 2))), 4)

        port_sharpe = 0.0
        if strategy_returns is not None and not strategy_returns.empty:
            r_sub = strategy_returns.reindex(idx).dropna()
            if len(r_sub) >= 3 and r_sub.std(ddof=1) > 1e-8:
                port_sharpe = round(float((r_sub.mean() * 252) / (r_sub.std(ddof=1) * np.sqrt(252))), 2)

        cands = {"RandomWalk": _rmse_for("RandomWalk"), "Kalman_StateSpace": _rmse_for("Kalman_StateSpace"), "Bayesian_Ridge": _rmse_for("Bayesian_Ridge")}
        valid_cands = {k: v for k, v in cands.items() if v is not None}
        winner_reg = min(valid_cands, key=valid_cands.get) if valid_cands else "RandomWalk"
        row_dict = {
            "Macro_Regime": str(reg),
            "OOS_Obs": len(idx),
            "Winning_Model": winner_reg,
            "RandomWalk_RMSE": cands["RandomWalk"],
            "Kalman_RMSE": cands["Kalman_StateSpace"],
            "Bayesian_Ridge_RMSE": cands["Bayesian_Ridge"],
            "Strategy_Sharpe": port_sharpe,
        }
        if macro_context is not None and not macro_context.empty:
            mc = macro_context.reindex(idx)
            if "DGS10" in mc.columns:
                row_dict["Avg_10Y_Yield_Pct"] = round(float(mc["DGS10"].mean()), 2)
            if "acm_term_premium" in mc.columns:
                row_dict["Avg_Term_Prem_Pct"] = round(float(mc["acm_term_premium"].mean()), 2)
            if "fisher_real_yield_10y" in mc.columns:
                row_dict["Avg_Real_Yield_Pct"] = round(float(mc["fisher_real_yield_10y"].mean()), 2)
            if "recession_prob_12m" in mc.columns:
                row_dict["Avg_Recession_Prob_Pct"] = round(float(mc["recession_prob_12m"].mean() * 100.0), 1)
        rows.append(row_dict)
    return pd.DataFrame(rows)

def evaluate_subperiod_stability(
    y_true: pd.Series,
    oos_preds: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows = []
    for m_name, pdf in oos_preds.items():
        if pdf.empty:
            continue
        df = pd.DataFrame({"y": y_true, "pred": pdf["y_pred"]}).dropna()
        if len(df) < 12:
            continue
        mid = len(df) // 2
        h1 = df.iloc[:mid]
        h2 = df.iloc[mid:]
        rmse_1 = float(np.sqrt(np.mean((h1["y"] - h1["pred"]) ** 2)))
        rmse_2 = float(np.sqrt(np.mean((h2["y"] - h2["pred"]) ** 2)))
        drift_pct = ((rmse_2 - rmse_1) / max(rmse_1, 1e-8)) * 100.0
        rows.append({
            "Model": m_name,
            "First_Half_RMSE": round(rmse_1, 4),
            "Second_Half_RMSE": round(rmse_2, 4),
            "RMSE_Drift_Pct": round(drift_pct, 1),
            "Stability_Flag": "STABLE" if abs(drift_pct) <= 35.0 else "REGIME_SHIFT_SENSITIVE",
        })
    return pd.DataFrame(rows)
