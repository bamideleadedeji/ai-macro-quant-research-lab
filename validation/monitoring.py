"""
Validation Module: Post-Deployment Model Drift, PSI & Calibration Monitoring
===========================================================================
Tracks live/recent out-of-sample model health against baseline validation behavior:
  - Coverage Drift (recent vs. baseline 90% prediction interval coverage)
  - CRPS Drift (probabilistic sharpness & calibration degradation)
  - Forecast Bias (systematic directional over/under-prediction)
  - Prediction Drift & Population Stability Index (PSI)
  - Automated Governance Retirement / Recalibration Alert Flags
"""
import numpy as np
import pandas as pd
from validation.calibration import evaluate_interval_calibration

def compute_population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Compute Population Stability Index (PSI) measuring distribution shift between
    baseline (`expected`) and recent (`actual`) series.
    PSI < 0.10: Stable | 0.10-0.25: Moderate Shift | > 0.25: Significant Drift.
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) < 10 or len(act) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_pct = np.maximum(exp_counts / len(exp), 1e-4)
    act_pct = np.maximum(act_counts / len(act), 1e-4)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 4)

def evaluate_production_monitoring(
    y_true: pd.Series,
    oos_preds: dict[str, pd.DataFrame],
    recent_window: int = 25,
) -> pd.DataFrame:
    """
    Evaluate baseline vs. recent production window drift across all models.
    """
    rows = []
    for m_name, pdf in oos_preds.items():
        if pdf.empty:
            continue
        df = pd.DataFrame({
            "y": y_true,
            "y_pred": pdf["y_pred"],
            "lower": pdf["lower"],
            "upper": pdf["upper"],
        }).dropna()
        if len(df) < recent_window + 15:
            continue

        base_df = df.iloc[:-recent_window]
        rec_df = df.iloc[-recent_window:]

        base_cal = evaluate_interval_calibration(base_df["y"], base_df[["y_pred", "lower", "upper"]])
        rec_cal = evaluate_interval_calibration(rec_df["y"], rec_df[["y_pred", "lower", "upper"]])

        rmse_drift = round(rec_cal.rmse - base_cal.rmse, 4)
        mae_drift = round(rec_cal.mae - base_cal.mae, 4)
        cov_drift = round(rec_cal.empirical_coverage - base_cal.empirical_coverage, 4)
        crps_drift = round(rec_cal.crps - base_cal.crps, 4)
        bias = round(float((rec_df["y_pred"] - rec_df["y"]).mean()), 4)
        pred_drift = round(float(rec_df["y_pred"].mean() - base_df["y_pred"].mean()), 4)
        psi = compute_population_stability_index(base_df["y_pred"].values, rec_df["y_pred"].values)

        if rec_cal.empirical_coverage < 0.70 or psi > 0.25 or crps_drift > 0.05:
            alert = "RECALIBRATION_ALERT"
        elif psi > 0.10 or abs(cov_drift) > 0.10:
            alert = "WATCH_DRIFT"
        else:
            alert = "HEALTHY"

        rows.append({
            "Model": m_name,
            "Baseline_Cov": base_cal.empirical_coverage,
            "Recent_Cov": rec_cal.empirical_coverage,
            "Rolling_RMSE_Drift": rmse_drift,
            "Rolling_MAE_Drift": mae_drift,
            "Coverage_Drift": cov_drift,
            "CRPS_Drift": crps_drift,
            "Forecast_Bias": bias,
            "Prediction_Drift": pred_drift,
            "Forecast_PSI": psi,
            "Monitor_Status": alert,
        })
    return pd.DataFrame(rows)

def compute_rolling_diagnostics(
    y_true: pd.Series,
    y_bench: pd.Series,
    pred_df: pd.DataFrame,
    window: int = 25,
) -> pd.DataFrame:
    """Compute rolling out-of-sample RMSE, 90% empirical coverage, and rolling DM t-stat vs. RandomWalk."""
    df = pd.DataFrame({
        "y": y_true,
        "b": y_bench,
        "p": pred_df["y_pred"],
        "lo": pred_df["lower"],
        "hi": pred_df["upper"],
    }).dropna()
    if len(df) < window + 5:
        return pd.DataFrame()

    sq_err_c = (df["y"] - df["p"]) ** 2
    sq_err_b = (df["y"] - df["b"]) ** 2
    loss_diff = sq_err_c - sq_err_b
    inside = ((df["y"] >= df["lo"]) & (df["y"] <= df["hi"])).astype(float)

    roll_rmse = np.sqrt(sq_err_c.rolling(window).mean())
    roll_cov = inside.rolling(window).mean()
    roll_mean_d = loss_diff.rolling(window).mean()
    roll_std_d = loss_diff.rolling(window).std(ddof=1).replace(0.0, np.nan)
    roll_dm_t = (roll_mean_d / (roll_std_d / np.sqrt(window))).fillna(0.0)

    return pd.DataFrame({
        "Rolling_RMSE": roll_rmse,
        "Rolling_Coverage_90pct": roll_cov,
        "Rolling_DM_tStat": roll_dm_t,
    }, index=df.index).dropna().round(4)

def compute_pit_histogram_diagnostics(
    y_true: pd.Series,
    pred_df: pd.DataFrame,
    nominal_coverage: float = 0.90,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, dict]:
    """
    Compute Probability Integral Transform (PIT) decile histogram and Kolmogorov-Smirnov
    uniformity test u_t = Phi((y_t - mu_t) / sigma_t) ~ Uniform(0, 1).
    """
    from scipy.stats import norm, kstest
    df = pd.DataFrame({
        "y": y_true,
        "p": pred_df["y_pred"],
        "lo": pred_df["lower"],
        "hi": pred_df["upper"],
    }).dropna()
    if len(df) < 15:
        return pd.DataFrame(), {"ks_stat": 0.0, "ks_p_value": 1.0, "pit_uniform_pass": True}

    z = float(norm.ppf(1.0 - (1.0 - nominal_coverage) / 2.0))
    sigma = np.maximum((df["hi"].values - df["lo"].values) / (2.0 * z), 1e-4)
    u = norm.cdf((df["y"].values - df["p"].values) / sigma)
    counts, edges = np.histogram(u, bins=n_bins, range=(0.0, 1.0))
    rel_freq = counts / len(u)
    hist_df = pd.DataFrame({
        "PIT_Bin": [f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(n_bins)],
        "Empirical_Density": np.round(rel_freq, 3),
        "Ideal_Uniform": round(1.0 / n_bins, 3),
    })
    ks_res = kstest(u, "uniform")
    summary = {
        "ks_stat": round(float(ks_res.statistic), 4),
        "ks_p_value": round(float(ks_res.pvalue), 4),
        "pit_uniform_pass": bool(ks_res.pvalue >= 0.05),
    }
    return hist_df, summary

