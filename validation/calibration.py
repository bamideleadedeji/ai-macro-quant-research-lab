"""
Validation Module: Probabilistic Calibration, Closed-Form CRPS & Split-Conformal Intervals
========================================================================================
Provides typed `CalibrationResult` diagnostics and causal expanding-window conformal
recalibration without future leakage.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm

@dataclass
class CalibrationResult:
    """Structured probabilistic forecast calibration and accuracy evaluation result."""
    empirical_coverage: float
    nominal_coverage: float
    calibration_error: float
    mean_width: float
    rmse: float
    mae: float
    crps: float

    def to_dict(self) -> dict:
        return {
            "empirical_coverage": self.empirical_coverage,
            "nominal_coverage": self.nominal_coverage,
            "calibration_error": self.calibration_error,
            "mean_width": self.mean_width,
            "rmse": self.rmse,
            "mae": self.mae,
            "crps": self.crps,
        }

    def __getitem__(self, key: str):
        return self.to_dict()[key]

    def get(self, key: str, default=None):
        return self.to_dict().get(key, default)

    def __iter__(self):
        return iter(self.to_dict())

def compute_gaussian_crps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """
    Compute closed-form Continuous Ranked Probability Score (CRPS) for Gaussian predictive
    distributions N(mu, sigma^2).

    Parameters
    ----------
    y_true : np.ndarray
        Realized target observations.
    mu : np.ndarray
        Predictive distribution means.
    sigma : np.ndarray
        Predictive distribution standard deviations.

    Returns
    -------
    float
        Mean CRPS across observations (lower indicates sharper, better-calibrated forecasts).

    References
    ----------
    Gneiting, T., & Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and
    Estimation. Journal of the American Statistical Association, 102(477), 359-378.
    """
    yt = np.asarray(y_true, dtype=float)
    m = np.asarray(mu, dtype=float)
    s = np.maximum(np.asarray(sigma, dtype=float), 1e-6)
    z = (yt - m) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - (1.0 / np.sqrt(np.pi)))
    return float(np.mean(crps))

def evaluate_interval_calibration(
    y_true: pd.Series,
    pred_df: pd.DataFrame,
    nominal_coverage: float = 0.90,
) -> CalibrationResult:
    """
    Evaluate empirical prediction-interval coverage, sharpness, and probabilistic CRPS.

    Parameters
    ----------
    y_true : pd.Series
        Realized out-of-sample target series.
    pred_df : pd.DataFrame
        Forecast frame containing columns `y_pred`, `lower`, and `upper`.
    nominal_coverage : float, default=0.90
        Target nominal interval coverage probability.

    Returns
    -------
    CalibrationResult
        Typed calibration and accuracy summary dataclass.
    """
    aligned = pd.DataFrame({"y": y_true}).join(pred_df[["y_pred", "lower", "upper"]], how="inner").dropna()
    if aligned.empty:
        return CalibrationResult(0.0, float(nominal_coverage), float(nominal_coverage), 0.0, 0.0, 0.0, 0.0)

    inside = (aligned["y"] >= aligned["lower"]) & (aligned["y"] <= aligned["upper"])
    cov = float(inside.mean())
    width = float((aligned["upper"] - aligned["lower"]).mean())
    z = float(norm.ppf(1.0 - (1.0 - nominal_coverage) / 2.0))
    implied_sigma = np.maximum((aligned["upper"].values - aligned["lower"].values) / (2.0 * z), 1e-5)
    crps_val = compute_gaussian_crps(aligned["y"].values, aligned["y_pred"].values, implied_sigma)

    rmse = float(np.sqrt(np.mean((aligned["y"] - aligned["y_pred"]) ** 2)))
    mae = float(np.mean(np.abs(aligned["y"] - aligned["y_pred"])))
    return CalibrationResult(
        empirical_coverage=round(cov, 4),
        nominal_coverage=round(float(nominal_coverage), 4),
        calibration_error=round(abs(cov - nominal_coverage), 4),
        mean_width=round(width, 4),
        rmse=round(rmse, 4),
        mae=round(mae, 4),
        crps=round(crps_val, 4),
    )

def apply_conformal_recalibration(
    y_true: pd.Series,
    pred_df: pd.DataFrame,
    alpha: float = 0.10,
    min_calib: int = 20,
) -> pd.DataFrame:
    """
    Apply causal expanding split-conformal prediction interval calibration.

    Parameters
    ----------
    y_true : pd.Series
        Realized target observations.
    pred_df : pd.DataFrame
        Raw model forecast frame with `y_pred`, `lower`, and `upper`.
    alpha : float, default=0.10
        Miscoverage rate (0.10 corresponds to 90% nominal intervals).
    min_calib : int, default=20
        Minimum strictly historical out-of-sample residuals required before adjusting intervals.

    Returns
    -------
    pd.DataFrame
        Recalibrated forecast frame preserving strict causal ordering (`s < t`).
    """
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

def decompose_forecast_mse(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Decompose Mean Squared Error into Bias^2 + Variance_Mismatch + Irreducible_Noise."""
    df = pd.DataFrame({"y": y_true, "p": y_pred}).dropna()
    if len(df) < 5:
        return {"mse": 0.0, "bias_sq": 0.0, "var_mismatch": 0.0, "noise_cov_term": 0.0}
    y = df["y"].values
    p = df["p"].values
    mse = float(np.mean((y - p) ** 2))
    bias_sq = float((np.mean(p) - np.mean(y)) ** 2)
    std_y = float(np.std(y, ddof=0))
    std_p = float(np.std(p, ddof=0))
    var_mismatch = float((std_p - std_y) ** 2)
    corr = float(np.corrcoef(y, p)[0, 1]) if (std_y > 1e-8 and std_p > 1e-8) else 0.0
    noise_term = float(2.0 * std_y * std_p * (1.0 - corr))
    return {
        "mse": round(mse, 6),
        "bias_sq": round(bias_sq, 6),
        "var_mismatch": round(var_mismatch, 6),
        "noise_cov_term": round(max(0.0, noise_term), 6),
    }

def bootstrap_rmse_gain_ci(
    y_true: pd.Series,
    y_bench: pd.Series,
    y_challenger: pd.Series,
    n_boot: int = 1000,
    random_state: int = 42,
) -> tuple[float, float, float]:
    """Compute point relative RMSE gain (%) and 95% block-bootstrap CI over RandomWalk."""
    df = pd.DataFrame({"y": y_true, "b": y_bench, "c": y_challenger}).dropna()
    if len(df) < 15:
        return (0.0, 0.0, 0.0)
    y, b, c = df["y"].values, df["b"].values, df["c"].values
    rmse_b = float(np.sqrt(np.mean((y - b) ** 2)))
    rmse_c = float(np.sqrt(np.mean((y - c) ** 2)))
    point_gain = ((rmse_b - rmse_c) / max(rmse_b, 1e-8)) * 100.0

    rng = np.random.default_rng(random_state)
    n = len(df)
    gains = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rb = float(np.sqrt(np.mean((y[idx] - b[idx]) ** 2)))
        rc = float(np.sqrt(np.mean((y[idx] - c[idx]) ** 2)))
        gains.append(((rb - rc) / max(rb, 1e-8)) * 100.0)
    lo = round(float(np.quantile(gains, 0.025)), 2)
    hi = round(float(np.quantile(gains, 0.975)), 2)
    return (round(point_gain, 2), lo, hi)

