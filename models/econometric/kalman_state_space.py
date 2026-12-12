"""
Econometric Model: Kalman Filter Local Linear Trend State-Space Yield Model
===========================================================================
1. Economic Question:
   Can recursive Bayesian state-space filtering separate persistent structural shifts in the
   equilibrium yield level and drift from high-frequency market microstructure noise?

2. Underlying Assumptions:
   - Observed yields equal an unobserved latent equilibrium level mu_t plus transitory noise:
     y_t = mu_t + eps_t,  eps_t ~ N(0, sigma_eps^2).
   - Both the latent level mu_t and stochastic drift beta_t evolve as random walks estimated
     recursively via the Kalman filter.

3. Key Equations:
   - Observation Equation: y_t = mu_t + eps_t
   - Level Transition:     mu_{t+1} = mu_t + beta_t + eta_t
   - Drift Transition:     beta_{t+1} = beta_t + zeta_t

4. Academic References:
   - Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems.
     Journal of Basic Engineering, 82(1), 35-45.
   - Harvey, A. C. (1989). Forecasting, Structural Time Series Models and the Kalman Filter.
     Cambridge University Press.

5. Why Included:
   Provides adaptive time-varying level/slope state estimation widely used on central-bank and
   fixed-income relative-value desks.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.statespace.structural import UnobservedComponents
from models.base_forecaster import BaseForecaster

class KalmanStateSpaceForecaster(BaseForecaster):
    name = "Kalman_StateSpace"
    family = "econometric"

    def __init__(self, target_level_col: str = "dgs10_level"):
        self.target_level_col = target_level_col
        self.filtered_drift_ = 0.0
        self.state_std_ = 0.25

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "KalmanStateSpaceForecaster":
        series = y.dropna().astype(float)
        if len(series) >= 35:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    uc = UnobservedComponents(series.values, level="local linear trend")
                    res = uc.fit(disp=False)
                    fc = res.get_forecast(steps=1)
                    pred_mean = float(fc.predicted_mean[0])
                    self.filtered_drift_ = pred_mean - float(series.iloc[-1])
                    self.state_std_ = float(max(np.sqrt(max(float(fc.var_pred_mean[0]), 1e-8)), 1e-4))
            except Exception:
                self.filtered_drift_ = 0.0
                self.state_std_ = float(max(series.diff().dropna().std(ddof=1), 1e-4))
        return self

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        z = float(norm.ppf(1.0 - alpha / 2.0))
        base = X[self.target_level_col].astype(float)
        pred = base + self.filtered_drift_
        return pd.DataFrame({
            "y_pred": pred,
            "lower": pred - z * self.state_std_,
            "upper": pred + z * self.state_std_,
        }, index=X.index)
