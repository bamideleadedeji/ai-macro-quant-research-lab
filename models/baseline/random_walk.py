import numpy as np
import pandas as pd
from scipy.stats import norm
from models.base_forecaster import BaseForecaster

class RandomWalkForecaster(BaseForecaster):
    """No-change random walk hurdle benchmark (y_{t+h} = y_t) with empirical residual intervals."""

    name = "RandomWalk"
    family = "baseline"

    def __init__(self, target_level_col: str = "dgs10_level"):
        self.target_level_col = target_level_col
        self.resid_std_ = 0.25

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomWalkForecaster":
        if self.target_level_col in X.columns:
            errs = (y - X[self.target_level_col]).dropna()
            if len(errs) > 5:
                self.resid_std_ = float(max(errs.std(ddof=1), 1e-4))
        return self

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        z = float(norm.ppf(1.0 - alpha / 2.0))
        pred = X[self.target_level_col].astype(float) if self.target_level_col in X.columns else pd.Series(0.0, index=X.index)
        return pd.DataFrame({
            "y_pred": pred,
            "lower": pred - z * self.resid_std_,
            "upper": pred + z * self.resid_std_,
        }, index=X.index)
