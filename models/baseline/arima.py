import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.arima.model import ARIMA
from models.base_forecaster import BaseForecaster

class ARIMAForecaster(BaseForecaster):
    """Classical ARIMA(p,d,q) univariate benchmark on target level series."""

    name = "ARIMA_111"
    family = "baseline"

    def __init__(self, order: tuple[int, int, int] = (1, 1, 1), target_level_col: str = "dgs10_level"):
        self.order = order
        self.target_level_col = target_level_col
        self.last_level_ = 0.0
        self.drift_ = 0.0
        self.resid_std_ = 0.25

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ARIMAForecaster":
        series = y.dropna().astype(float)
        if len(series) >= 30:
            self.last_level_ = float(series.iloc[-1])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ARIMA(series.values, order=self.order).fit()
                fc = float(res.forecast(steps=1)[0])
                self.drift_ = fc - self.last_level_
                self.resid_std_ = float(max(np.std(res.resid, ddof=1), 1e-4))
            except Exception:
                self.drift_ = 0.0
                self.resid_std_ = float(max(series.diff().dropna().std(ddof=1), 1e-4))
        return self

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        z = float(norm.ppf(1.0 - alpha / 2.0))
        base = X[self.target_level_col].astype(float) if self.target_level_col in X.columns else pd.Series(self.last_level_, index=X.index)
        pred = base + self.drift_
        return pd.DataFrame({
            "y_pred": pred,
            "lower": pred - z * self.resid_std_,
            "upper": pred + z * self.resid_std_,
        }, index=X.index)
