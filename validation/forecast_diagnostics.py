"""
Validation Module: Mincer-Zarnowitz, Clark-West & Giacomini-White Forecast Diagnostics
======================================================================================
1. Economic & Statistical Question:
   Are out-of-sample yield forecasts unbiased and informationally efficient (Mincer-Zarnowitz),
   do nested macro models beat a Random Walk after accounting for parameter estimation noise
   (Clark-West), and does relative forecast accuracy vary conditionally across regimes (Giacomini-White)?

2. Key Equations:
   - Mincer-Zarnowitz: y_{t+h} = alpha + beta * y_hat_{t+h} + eps_{t+h},  H0: (alpha, beta) = (0, 1)
   - Clark-West Adjusted Loss Differential:
       f_{t+h} = (y_{t+h} - y_bench)^2 - [(y_{t+h} - y_model)^2 - (y_bench - y_model)^2]
   - Giacomini-White Conditional Test: Regresses loss differential d_{t+h} on lagged state z_t.

3. Academic References:
   - Mincer, J., & Zarnowitz, V. (1969). The Evaluation of Economic Forecasts. NBER.
   - Clark, T. E., & West, K. D. (2007). Approximately Normal Tests for Equal Predictive Accuracy
     in Nested Models. Journal of Econometrics, 138(1), 291-311.
   - Giacomini, R., & White, H. (2006). Tests of Conditional Predictive Ability. Econometrica, 74(6), 1545-1578.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, chi2

def mincer_zarnowitz_test(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(yt) | np.isnan(yp))
    yt, yp = yt[mask], yp[mask]
    if len(yt) < 12 or np.std(yp) < 1e-10:
        return {"alpha": 0.0, "beta": 1.0, "r_squared": 0.0, "joint_f_pvalue": 1.0, "unbiased_5pct": False}

    X = sm.add_constant(yp)
    ols = sm.OLS(yt, X).fit(cov_type="HC3")
    alpha_hat = float(ols.params[0])
    beta_hat = float(ols.params[1])
    wald = ols.wald_test("const = 0, x1 = 1", scalar=True)
    p_val = float(wald.pvalue)
    return {
        "alpha": round(alpha_hat, 4),
        "beta": round(beta_hat, 4),
        "r_squared": round(float(ols.rsquared), 4),
        "joint_f_pvalue": round(p_val, 4),
        "unbiased_5pct": bool(p_val >= 0.05),
    }

def clark_west_test(y_true: np.ndarray, y_pred_nested: np.ndarray, y_pred_benchmark: np.ndarray) -> dict:
    yt = np.asarray(y_true, dtype=float)
    ym = np.asarray(y_pred_nested, dtype=float)
    yb = np.asarray(y_pred_benchmark, dtype=float)
    mask = ~(np.isnan(yt) | np.isnan(ym) | np.isnan(yb))
    yt, ym, yb = yt[mask], ym[mask], yb[mask]
    n = len(yt)
    if n < 10:
        return {"cw_stat": 0.0, "one_sided_pvalue": 1.0, "nested_beats_rw_5pct": False}

    e_b = yt - yb
    e_m = yt - ym
    adj = (yb - ym) ** 2
    f_t = (e_b ** 2) - ((e_m ** 2) - adj)
    f_mean = float(np.mean(f_t))
    f_std = float(np.std(f_t, ddof=1))
    if f_std <= 1e-14:
        return {"cw_stat": 0.0, "one_sided_pvalue": 1.0, "nested_beats_rw_5pct": False}

    cw_stat = float(f_mean / (f_std / np.sqrt(n)))
    p_val = float(1.0 - norm.cdf(cw_stat))
    return {
        "cw_stat": round(cw_stat, 4),
        "one_sided_pvalue": round(p_val, 4),
        "nested_beats_rw_5pct": bool((cw_stat > 0.0) and (p_val < 0.05)),
    }

def giacomini_white_test(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_benchmark: np.ndarray,
    conditioning_var: np.ndarray | None = None,
) -> dict:
    yt = np.asarray(y_true, dtype=float)
    ym = np.asarray(y_pred_model, dtype=float)
    yb = np.asarray(y_pred_benchmark, dtype=float)
    mask = ~(np.isnan(yt) | np.isnan(ym) | np.isnan(yb))
    if conditioning_var is not None:
        zc = np.asarray(conditioning_var, dtype=float)
        mask = mask & (~np.isnan(zc))
        zc = zc[mask]
    else:
        zc = np.zeros(int(mask.sum()))
    yt, ym, yb = yt[mask], ym[mask], yb[mask]
    n = len(yt)
    if n < 15:
        return {"gw_wald_stat": 0.0, "p_value": 1.0, "conditional_diff_5pct": False}

    d_t = ((yt - ym) ** 2) - ((yt - yb) ** 2)
    if conditioning_var is not None and np.std(zc) > 1e-10:
        H = np.column_stack([np.ones(n), zc])
    else:
        H = np.column_stack([np.ones(n - 1), d_t[:-1]])
        d_t = d_t[1:]
        n = len(d_t)

    Z = H * d_t[:, None]
    z_bar = Z.mean(axis=0)
    S = (Z.T @ Z) / n
    try:
        wald = float(n * (z_bar @ np.linalg.pinv(S) @ z_bar))
        df = H.shape[1]
        p_val = float(1.0 - chi2.cdf(wald, df=df))
    except Exception:
        wald, p_val = 0.0, 1.0

    return {
        "gw_wald_stat": round(wald, 4),
        "p_value": round(p_val, 4),
        "conditional_diff_5pct": bool(p_val < 0.05),
    }
