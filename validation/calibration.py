import numpy as np
import pandas as pd
from scipy.stats import norm

def compute_gaussian_crps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """
    Exact closed-form Continuous Ranked Probability Score (CRPS) for Gaussian predictive
    distributions N(mu, sigma^2) (Gneiting & Raftery, 2007). Lower CRPS is better.
    """
    yt = np.asarray(y_true, dtype=float)
    m = np.asarray(mu, dtype=float)
    s = np.maximum(np.asarray(sigma, dtype=float), 1e-6)
    z = (yt - m) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - (1.0 / np.sqrt(np.pi)))
    return float(np.mean(crps))

def evaluate_interval_calibration(y_true: pd.Series, pred_df: pd.DataFrame, nominal_coverage: float = 0.90) -> dict:
    aligned = pd.DataFrame({"y": y_true}).join(pred_df[["y_pred", "lower", "upper"]], how="inner").dropna()
    if aligned.empty:
        return {
            "empirical_coverage": 0.0, "nominal_coverage": nominal_coverage,
            "calibration_error": nominal_coverage, "mean_width": 0.0, "rmse": 0.0, "mae": 0.0, "crps": 0.0,
        }

    inside = (aligned["y"] >= aligned["lower"]) & (aligned["y"] <= aligned["upper"])
    cov = float(inside.mean())
    width = float((aligned["upper"] - aligned["lower"]).mean())
    z = float(norm.ppf(1.0 - (1.0 - nominal_coverage) / 2.0))
    implied_sigma = np.maximum((aligned["upper"].values - aligned["lower"].values) / (2.0 * z), 1e-5)
    crps_val = compute_gaussian_crps(aligned["y"].values, aligned["y_pred"].values, implied_sigma)

    rmse = float(np.sqrt(np.mean((aligned["y"] - aligned["y_pred"]) ** 2)))
    mae = float(np.mean(np.abs(aligned["y"] - aligned["y_pred"])))
    return {
        "empirical_coverage": round(cov, 4),
        "nominal_coverage": round(float(nominal_coverage), 4),
        "calibration_error": round(abs(cov - nominal_coverage), 4),
        "mean_width": round(width, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "crps": round(crps_val, 4),
    }

def apply_conformal_recalibration(
    y_true: pd.Series,
    pred_df: pd.DataFrame,
    alpha: float = 0.10,
    min_calib: int = 20,
) -> pd.DataFrame:
    out = pred_df.copy()
    aligned = pd.DataFrame({"y": y_true, "p": out["y_pred"]}).dropna()
    if len(aligned) <= min_calib:
        return out

    abs_errs = (aligned["y"] - aligned["p"]).abs()
    q_level = 1.0 - float(alpha)
    for i in range(min_calib, len(aligned)):
        dt = aligned.index[i]
        past_errs = abs_errs.iloc[:i].values
        q_hat = float(np.quantile(past_errs, q_level))
        pred_val = float(out.loc[dt, "y_pred"])
        out.loc[dt, "lower"] = pred_val - q_hat
        out.loc[dt, "upper"] = pred_val + q_hat
    return out
