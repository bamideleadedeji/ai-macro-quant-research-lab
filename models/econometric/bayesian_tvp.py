"""
Econometric Module: Bayesian Posterior Predictive Hierarchy (BayesianForecastBase -> BayesianRidge -> TVP)
========================================================================================================
1. Economic & Statistical Question:
   How can macro yield forecasting incorporate parameter estimation uncertainty P(w | D) and
   time-varying factor loadings into full posterior predictive distributions P(y_{t+h} | x_*, D)?

2. Key Equations:
   - Predictive Mean:     mu_* = y_t + x_*^T m_N
   - Predictive Variance: sigma_*^2 = sigma_y^2 + x_*^T S_N x_*
   - TVP Decay Weights:   w_t = lambda^{T - t} (exponential forgetting for structural drift)

3. Academic References:
   - MacKay, D. J. C. (1992). Bayesian Interpolation. Neural Computation, 4(3), 415-447.
   - Tipping, M. E. (2001). Sparse Bayesian Learning and the Relevance Vector Machine. JMLR, 1, 211-244.
   - Koop, G., & Korobilis, D. (2013). Large Time-Varying Parameter VARs. Journal of Econometrics.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from models.base_forecaster import BaseForecaster

@dataclass
class ForecastResult:
    mean: pd.Series
    variance: pd.Series
    std: pd.Series
    lower90: pd.Series
    upper90: pd.Series
    lower95: pd.Series
    upper95: pd.Series
    posterior_weights: np.ndarray
    residual_variance: float

class BayesianForecastBase(BaseForecaster):
    family = "bayesian_econometric"

    def predict_distribution(self, X: pd.DataFrame) -> ForecastResult:
        raise NotImplementedError

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        dist = self.predict_distribution(X)
        z = float(norm.ppf(1.0 - alpha / 2.0))
        return pd.DataFrame({
            "y_pred": dist.mean,
            "lower": dist.mean - z * dist.std,
            "upper": dist.mean + z * dist.std,
        }, index=X.index)

class BayesianRidgeModel(BayesianForecastBase):
    name = "Bayesian_Ridge"

    def __init__(self, target_level_col: str = "dgs10_level"):
        self.target_level_col = target_level_col
        self.scaler_ = StandardScaler()
        self.bayes_ = BayesianRidge(max_iter=300, compute_score=True)
        self.feature_cols_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BayesianRidgeModel":
        self.feature_cols_ = list(X.columns)
        Xc = X[self.feature_cols_].fillna(0.0)
        dy = (y - Xc[self.target_level_col]).astype(float)
        Xs = self.scaler_.fit_transform(Xc.values)
        self.bayes_.fit(Xs, dy.values)
        return self

    def predict_distribution(self, X: pd.DataFrame) -> ForecastResult:
        Xc = X[self.feature_cols_].fillna(0.0)
        Xs = self.scaler_.transform(Xc.values)
        dy_mean, dy_std = self.bayes_.predict(Xs, return_std=True)
        base = Xc[self.target_level_col].values
        mean_s = pd.Series(base + dy_mean, index=X.index)
        std_s = pd.Series(np.maximum(dy_std, 1e-4), index=X.index)
        var_s = std_s ** 2
        res_var = float(1.0 / max(float(self.bayes_.alpha_), 1e-8))
        return ForecastResult(
            mean=mean_s,
            variance=var_s,
            std=std_s,
            lower90=mean_s - 1.64485 * std_s,
            upper90=mean_s + 1.64485 * std_s,
            lower95=mean_s - 1.95996 * std_s,
            upper95=mean_s + 1.95996 * std_s,
            posterior_weights=np.asarray(self.bayes_.coef_, dtype=float),
            residual_variance=res_var,
        )

class TVPModel(BayesianRidgeModel):
    """Time-Varying Parameter (TVP) Bayesian Model with exponential forgetting weights."""
    name = "Bayesian_TVP"

    def __init__(self, target_level_col: str = "dgs10_level", decay: float = 0.992):
        super().__init__(target_level_col=target_level_col)
        self.decay = float(np.clip(decay, 0.90, 1.0))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TVPModel":
        self.feature_cols_ = list(X.columns)
        Xc = X[self.feature_cols_].fillna(0.0)
        dy = (y - Xc[self.target_level_col]).astype(float)
        Xs = self.scaler_.fit_transform(Xc.values)
        n = len(Xs)
        sample_w = self.decay ** np.arange(n - 1, -1, -1)
        self.bayes_.fit(Xs, dy.values, sample_weight=sample_w)
        return self
