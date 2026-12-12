"""
Validation Module: Regime-Conditional Performance & Sub-Period Stability Diagnostics
====================================================================================
Evaluates whether out-of-sample forecast accuracy and 90% interval calibration remain
stable across macro regimes and across early vs. late sub-periods.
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

def evaluate_subperiod_stability(
    y_true: pd.Series,
    oos_preds: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compares First-Half vs. Second-Half OOS RMSE to measure structural stability."""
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
