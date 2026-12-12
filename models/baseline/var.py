"""
Econometric Model: Vector Autoregression (VAR) & Granger-Causality Joint Yield Dynamics
=======================================================================================
1. Economic Question:
   Do lagged movements in short-term rates (2Y yield) and term-structure slope (10Y-2Y spread)
   jointly Granger-cause and improve forecasts of the 10-Year Treasury yield?

2. Underlying Assumptions:
   - Yield-curve maturities co-move endogenously rather than evolving in isolation.
   - First-differenced yield changes [Delta y_{10Y,t}, Delta y_{2Y,t}, Delta S_t] are covariance-
     stationary over the expanding estimation window.

3. Key Equations:
   - VAR(p) System: Delta Y_t = c + sum_{k=1}^p A_k * Delta Y_{t-k} + u_t,  u_t ~ N(0, Sigma)
   - Level Forecast: y_hat_{10Y, t+1} = y_{10Y, t} + e_1' * E_t[Delta Y_{t+1}]

4. Academic References:
   - Sims, C. A. (1980). Macroeconomics and Reality. Econometrica, 48(1), 1-48.
   - Granger, C. W. J. (1969). Investigating Causal Relations by Econometric Models and
     Cross-spectral Methods. Econometrica, 37(3), 424-438.

5. Why Included:
   Captures cross-maturity feedback loops missed by univariate ARIMA models before introducing
   nonlinear machine-learning challengers.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.api import VAR
from models.base_forecaster import BaseForecaster

class VARMacroForecaster(BaseForecaster):
    name = "VAR_YieldCurve"
    family = "baseline"

    def __init__(self, maxlags: int = 2, target_level_col: str = "dgs10_level"):
        self.maxlags = maxlags
        self.target_level_col = target_level_col
        self.expected_chg_ = 0.0
        self.resid_std_ = 0.25
        self.granger_pvalues_: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "VARMacroForecaster":
        cols = [c for c in ["dgs10_level", "dgs2_level", "term_spread_10y2y"] if c in X.columns]
        if self.target_level_col not in cols:
            cols = [self.target_level_col] + cols
        if len(cols) < 2 or len(X) < 45:
            return self

        diff_df = X[cols].astype(float).diff().dropna()
        if len(diff_df) < 35:
            return self

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = VAR(diff_df)
                res = model.fit(maxlags=self.maxlags, ic="aic")
                lag_ord = max(1, res.k_ar)
                fc = res.forecast(diff_df.values[-lag_ord:], steps=1)
                target_idx = cols.index(self.target_level_col)
                self.expected_chg_ = float(fc[0, target_idx])
                self.resid_std_ = float(max(np.std(res.resid.iloc[:, target_idx], ddof=1), 1e-4))

                for cause_col in cols:
                    if cause_col != self.target_level_col:
                        gtest = res.test_causality(self.target_level_col, [cause_col], kind="f")
                        self.granger_pvalues_[cause_col] = round(float(gtest.pvalue), 4)
        except Exception:
            self.expected_chg_ = 0.0
            self.resid_std_ = float(max(diff_df[self.target_level_col].std(ddof=1), 1e-4))
        return self

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        z = float(norm.ppf(1.0 - alpha / 2.0))
        base = X[self.target_level_col].astype(float)
        pred = base + self.expected_chg_
        return pd.DataFrame({
            "y_pred": pred,
            "lower": pred - z * self.resid_std_,
            "upper": pred + z * self.resid_std_,
        }, index=X.index)
