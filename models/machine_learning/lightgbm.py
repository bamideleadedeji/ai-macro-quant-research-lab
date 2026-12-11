import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from models.base_forecaster import BaseForecaster

class GBDTMacroForecaster(BaseForecaster):
    """Gradient Boosted Decision Trees challenger for nonlinear macro regime interactions."""

    name = "GBDT_Macro"
    family = "machine_learning"

    def __init__(self, target_level_col: str = "dgs10_level", random_state: int = 42):
        self.target_level_col = target_level_col
        self.model_ = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=10, random_state=random_state
        )
        self.feature_cols_: list[str] = []
        self.resid_std_ = 0.25

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GBDTMacroForecaster":
        self.feature_cols_ = list(X.columns)
        X_clean = X[self.feature_cols_].fillna(0.0)
        dy = (y - X_clean[self.target_level_col]).astype(float)
        self.model_.fit(X_clean.values, dy.values)
        preds = X_clean[self.target_level_col].values + self.model_.predict(X_clean.values)
        errs = y.values - preds
        if len(errs) > 5:
            self.resid_std_ = float(max(np.std(errs, ddof=1), 1e-4))
        return self

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        z = float(norm.ppf(1.0 - alpha / 2.0))
        X_clean = X[self.feature_cols_].fillna(0.0)
        pred = pd.Series(
            X_clean[self.target_level_col].values + self.model_.predict(X_clean.values),
            index=X.index,
        )
        return pd.DataFrame({
            "y_pred": pred,
            "lower": pred - z * self.resid_std_,
            "upper": pred + z * self.resid_std_,
        }, index=X.index)
