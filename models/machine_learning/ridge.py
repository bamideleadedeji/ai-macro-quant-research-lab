import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from models.base_forecaster import BaseForecaster

class RidgeMacroForecaster(BaseForecaster):
    """L2-regularized linear macro factor challenger predicting yield changes over horizon `h`."""

    name = "Ridge_Macro"
    family = "machine_learning"

    def __init__(self, alpha_reg: float = 10.0, target_level_col: str = "dgs10_level"):
        self.alpha_reg = alpha_reg
        self.target_level_col = target_level_col
        self.pipe_ = make_pipeline(StandardScaler(), Ridge(alpha=alpha_reg, random_state=42))
        self.feature_cols_: list[str] = []
        self.resid_std_ = 0.25

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeMacroForecaster":
        self.feature_cols_ = list(X.columns)
        X_clean = X[self.feature_cols_].fillna(0.0)
        dy = (y - X_clean[self.target_level_col]).astype(float)
        self.pipe_.fit(X_clean.values, dy.values)
        preds = X_clean[self.target_level_col].values + self.pipe_.predict(X_clean.values)
        errs = y.values - preds
        if len(errs) > 5:
            self.resid_std_ = float(max(np.std(errs, ddof=1), 1e-4))
        return self

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        z = float(norm.ppf(1.0 - alpha / 2.0))
        X_clean = X[self.feature_cols_].fillna(0.0)
        pred = pd.Series(
            X_clean[self.target_level_col].values + self.pipe_.predict(X_clean.values),
            index=X.index,
        )
        return pd.DataFrame({
            "y_pred": pred,
            "lower": pred - z * self.resid_std_,
            "upper": pred + z * self.resid_std_,
        }, index=X.index)
