"""
Econometric Model: Kalman Filter Local Linear Trend State-Space Yield Model
===========================================================================
1. Economic Question:
   Can recursive Bayesian state-space filtering separate persistent structural shifts in the
   equilibrium yield level and drift from high-frequency market microstructure noise?

2. Key Equations:
   - Observation Equation: y_t = mu_t + eps_t
   - Level Transition:     mu_{t+1} = mu_t + beta_t + eta_t
   - Drift Transition:     beta_{t+1} = beta_t + zeta_t
   - Multi-Step Forecast Variance (Horizon h): Var(y_{t+h} | F_t) scales with h-step state + obs covariance.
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

    def __init__(self, target_level_col: str = "dgs10_level", horizon: int = 21):
        self.target_level_col = target_level_col
        self.horizon = max(1, int(horizon))
        self.filtered_drift_ = 0.0
        self.state_std_ = 0.25

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "KalmanStateSpaceForecaster":
        series = y.dropna().astype(float)
        h = self.horizon
        if len(series) >= 35:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    uc = UnobservedComponents(series.values, level="local linear trend")
                    res = uc.fit(disp=False)
                    fc = res.get_forecast(steps=h)
                    pred_mean = float(fc.predicted_mean[-1])
                    self.filtered_drift_ = pred_mean - float(series.iloc[-1])
                    # Full h-step forecast error standard deviation (not 1-step mean SE)
                    h_var = float(fc.var_pred_mean[-1])
                    emp_h_std = float(series.diff(h).dropna().std(ddof=1)) if len(series) > h + 10 else float(series.diff().dropna().std(ddof=1) * np.sqrt(h))
                    self.state_std_ = float(max(np.sqrt(max(h_var, 1e-8)), emp_h_std, 1e-4))
            except Exception:
                self.filtered_drift_ = 0.0
                emp_h_std = float(series.diff(h).dropna().std(ddof=1)) if len(series) > h + 10 else float(series.diff().dropna().std(ddof=1) * np.sqrt(h))
                self.state_std_ = float(max(emp_h_std, 1e-4))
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
