import numpy as np
import pandas as pd

def evaluate_interval_calibration(y_true: pd.Series, pred_df: pd.DataFrame, nominal_coverage: float = 0.90) -> dict:
    aligned = pd.DataFrame({"y": y_true}).join(pred_df[["y_pred", "lower", "upper"]], how="inner").dropna()
    if aligned.empty:
        return {"empirical_coverage": 0.0, "nominal_coverage": nominal_coverage, "mean_width": 0.0, "rmse": 0.0, "mae": 0.0}

    inside = (aligned["y"] >= aligned["lower"]) & (aligned["y"] <= aligned["upper"])
    rmse = float(np.sqrt(np.mean((aligned["y"] - aligned["y_pred"]) ** 2)))
    mae = float(np.mean(np.abs(aligned["y"] - aligned["y_pred"])))
    return {
        "empirical_coverage": round(float(inside.mean()), 4),
        "nominal_coverage": round(float(nominal_coverage), 4),
        "mean_width": round(float((aligned["upper"] - aligned["lower"]).mean()), 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }

def apply_conformal_recalibration(
    y_true: pd.Series,
    pred_df: pd.DataFrame,
    alpha: float = 0.10,
    min_calib: int = 20,
) -> pd.DataFrame:
    """
    Causal Expanding Split-Conformal Interval Calibration (Vovk et al., 2005):
    At each out-of-sample step t, adjusts interval half-width using the empirical (1 - alpha)
    quantile of past absolute out-of-sample residuals |y_s - y_hat_s| (s < t).
    Guarantees finite-sample marginal coverage ~ (1 - alpha) without look-ahead bias.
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
