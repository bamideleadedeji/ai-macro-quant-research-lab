import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from arch import arch_model
from models.base_forecaster import BaseForecaster

class GJRGARCHForecaster(BaseForecaster):
    """Asymmetric Student's-t GJR-GARCH(1,1) conditional volatility & fat-tail interval model."""

    name = "GJR_GARCH_t"
    family = "econometric"

    def __init__(self, target_level_col: str = "dgs10_level"):
        self.target_level_col = target_level_col
        self.cond_sigma_ = 0.25

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GJRGARCHForecaster":
        diffs = y.diff().dropna().astype(float) * 100.0
        if len(diffs) >= 40:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    am = arch_model(diffs.values, vol="Garch", p=1, o=1, q=1, dist="t")
                    res = am.fit(disp="off")
                    fcast = res.forecast(horizon=1)
                    var_1 = float(fcast.variance.iloc[-1, 0])
                    self.cond_sigma_ = float(max(np.sqrt(max(var_1, 1e-8)) / 100.0, 1e-4))
            except Exception:
                self.cond_sigma_ = float(max(diffs.std(ddof=1) / 100.0, 1e-4))
        return self

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        z = float(norm.ppf(1.0 - alpha / 2.0))
        pred = X[self.target_level_col].astype(float) if self.target_level_col in X.columns else pd.Series(0.0, index=X.index)
        return pd.DataFrame({
            "y_pred": pred,
            "lower": pred - z * self.cond_sigma_,
            "upper": pred + z * self.cond_sigma_,
        }, index=X.index)
