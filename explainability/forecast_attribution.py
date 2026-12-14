"""
Explainability Module: Step-Over-Step Forecast Change Attribution & Multi-Period Timeline
========================================================================================
Decomposes changes in out-of-sample yield forecasts (Delta y_hat) into underlying economic
factor contributions across both the latest revision and a multi-period historical timeline.
"""
import numpy as np
import pandas as pd
from models.machine_learning.ridge import RidgeMacroForecaster

DRIVER_LABELS = {
    "dgs10_level": "1. Persistent Rate Anchor (10Y Level)",
    "dgs2_level": "2. Policy & Front-End Path (2Y Level)",
    "ns_slope": "3. Yield Curve Slope (Nelson-Siegel)",
    "ns_curvature": "4. Belly Curvature (Nelson-Siegel)",
    "acm_term_premium": "5. Term Premium & Fiscal Risk",
    "fisher_real_yield": "6. Fisher Real Yield & Inflation",
    "financial_conditions_stress": "7. Financial Conditions & VIX Stress",
}

def decompose_forecast_change(
    fitted_ridge: RidgeMacroForecaster,
    X_features: pd.DataFrame,
) -> pd.DataFrame:
    if len(X_features) < 2 or not hasattr(fitted_ridge, "pipe_") or not fitted_ridge.feature_cols_:
        return pd.DataFrame()

    cols = fitted_ridge.feature_cols_
    scaler = fitted_ridge.pipe_.named_steps["standardscaler"]
    ridge_est = fitted_ridge.pipe_.named_steps["ridge"]

    X_pair = X_features[cols].iloc[-2:].fillna(0.0)
    Xs = scaler.transform(X_pair.values)
    dx_std = Xs[1] - Xs[0]
    coefs = ridge_est.coef_

    base_change = float(X_pair[fitted_ridge.target_level_col].iloc[1] - X_pair[fitted_ridge.target_level_col].iloc[0])
    total_pred = fitted_ridge.predict_with_intervals(X_pair)["y_pred"]
    total_delta = float(total_pred.iloc[1] - total_pred.iloc[0])

    rows = []
    explained_sum = 0.0
    for col, c_val, dx in zip(cols, coefs, dx_std):
        contrib = float(c_val * dx)
        if col == fitted_ridge.target_level_col:
            contrib += base_change
        explained_sum += contrib
        rows.append({
            "Macro_Driver": DRIVER_LABELS.get(col, col),
            "Feature": col,
            "Prior_Value": round(float(X_pair[col].iloc[0]), 4),
            "Current_Value": round(float(X_pair[col].iloc[1]), 4),
            "Forecast_Delta_bps": round(contrib * 100.0, 2),
        })

    residual_bps = round((total_delta - explained_sum) * 100.0, 2)
    rows.append({
        "Macro_Driver": "8. Unexplained / Shrinkage Residual",
        "Feature": "residual",
        "Prior_Value": 0.0,
        "Current_Value": 0.0,
        "Forecast_Delta_bps": residual_bps,
    })
    rows.append({
        "Macro_Driver": "TOTAL FORECAST REVISION (bps)",
        "Feature": "total",
        "Prior_Value": round(float(total_pred.iloc[0]), 4),
        "Current_Value": round(float(total_pred.iloc[1]), 4),
        "Forecast_Delta_bps": round(total_delta * 100.0, 2),
    })
    return pd.DataFrame(rows)

def compute_forecast_explainability_timeline(
    fitted_ridge: RidgeMacroForecaster,
    X_features: pd.DataFrame,
    lookback_days: int = 30,
) -> pd.DataFrame:
    """Builds a multi-date timeline of daily forecast revisions (bps) by macro factor."""
    if len(X_features) < 5 or not hasattr(fitted_ridge, "pipe_") or not fitted_ridge.feature_cols_:
        return pd.DataFrame()
    scaler = fitted_ridge.pipe_.named_steps["standardscaler"]
    ridge_est = fitted_ridge.pipe_.named_steps["ridge"]

    sub = X_features[fitted_ridge.feature_cols_].tail(lookback_days + 1).fillna(0.0)
    Xs = scaler.transform(sub.values)
    dX = np.diff(Xs, axis=0)
    coefs = ridge_est.coef_
    base_idx = fitted_ridge.feature_cols_.index(fitted_ridge.target_level_col)
    base_diff = np.diff(sub[fitted_ridge.target_level_col].values)

    contrib_mat = dX * coefs[None, :] * 100.0
    contrib_mat[:, base_idx] += base_diff * 100.0
    return pd.DataFrame(contrib_mat, index=sub.index[1:], columns=fitted_ridge.feature_cols_).round(2)
