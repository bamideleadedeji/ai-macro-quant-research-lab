import numpy as np
import pandas as pd

def evaluate_interval_calibration(y_true: pd.Series, pred_df: pd.DataFrame, nominal_coverage: float = 0.90) -> dict:
    """Measures empirical prediction-interval coverage and mean interval sharpness."""
    aligned = pd.DataFrame({"y": y_true}).join(pred_df[["y_pred", "lower", "upper"]], how="inner").dropna()
    if aligned.empty:
        return {"empirical_coverage": 0.0, "nominal_coverage": nominal_coverage, "mean_width": 0.0, "rmse": 0.0}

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
