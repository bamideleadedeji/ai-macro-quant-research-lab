"""
Model Interpretation Registry: Economic Hypotheses, Assumptions & Failure Modes
================================================================================
Provides structured institutional documentation for every econometric and ML challenger
so investment committees understand *when* each model should outperform and *when* it fails.
"""
import pandas as pd

MODEL_ECONOMIC_CARDS = [
    {
        "Model": "RandomWalk",
        "Economic_Hypothesis": "Efficient-market martingale benchmark: yields incorporate all public information.",
        "Core_Assumptions": "Unpredictable i.i.d. yield innovations; zero mean drift over short horizons.",
        "When_It_Outperforms": "During tranquil policy pauses or when macro noise overwhelms weak signals.",
        "When_It_Fails": "At monetary policy turning points and persistent inflation/disinflation trends.",
    },
    {
        "Model": "ARIMA_111",
        "Economic_Hypothesis": "Univariate yield changes exhibit short-run autocorrelation and mean-reversion.",
        "Core_Assumptions": "Linear time-invariant ARMA dynamics on first-differenced yields.",
        "When_It_Outperforms": "Smooth interest-rate momentum cycles without structural regime breaks.",
        "When_It_Fails": "Abrupt central-bank emergency rate cuts/hikes or nonlinear volatility spikes.",
    },
    {
        "Model": "VAR_YieldCurve",
        "Economic_Hypothesis": "Short rates (2Y) and term spread (10Y-2Y) jointly Granger-cause long yields (10Y).",
        "Core_Assumptions": "Covariance-stationary joint linear dynamics across term-structure maturities.",
        "When_It_Outperforms": "Fed tightening/easing cycles where front-end repricing leads the 10Y.",
        "When_It_Fails": "Fiscal supply shocks or quantitative easing where long-end term premia move independently.",
    },
    {
        "Model": "Kalman_StateSpace",
        "Economic_Hypothesis": "Observed yields reflect a latent equilibrium level + stochastic drift plus market noise.",
        "Core_Assumptions": "Gaussian state-space local linear trend filtered recursively via Kalman gain.",
        "When_It_Outperforms": "Gradual structural shifts in neutral rates (r*) amid noisy daily trading.",
        "When_It_Fails": "Sudden discontinuous macro jumps where smooth state filtering lags.",
    },
    {
        "Model": "GJR_GARCH_t",
        "Economic_Hypothesis": "Yield volatility clusters asymmetrically with fat-tailed (Student's-t) shock innovations.",
        "Core_Assumptions": "Conditional variance responds asymmetrically to positive vs. negative rate shocks.",
        "When_It_Outperforms": "Prediction-interval calibration during rate-volatility spikes and FOMC stress.",
        "When_It_Fails": "Directional point-level forecasting when conditional mean drift is near zero.",
    },
    {
        "Model": "Ridge_Macro",
        "Economic_Hypothesis": "L2-regularized linear combination of curve factors, term premium & FCI drives yield changes.",
        "Core_Assumptions": "Additive linear factor loadings stabilized against multicollinearity via L2 penalty.",
        "When_It_Outperforms": "Multi-factor macro environments with correlated curve and inflation predictors.",
        "When_It_Fails": "Sharp threshold nonlinearities (e.g., VIX panic flight-to-quality reversals).",
    },
    {
        "Model": "GBDT_Macro",
        "Economic_Hypothesis": "Nonlinear interaction effects across curve slope, term premium & VIX govern yield shifts.",
        "Core_Assumptions": "Piecewise constant tree splits generalize out-of-sample without overfitting.",
        "When_It_Outperforms": "Regime-dependent interactions (e.g., high inflation + inverted curve + VIX spike).",
        "When_It_Fails": "Small sample regimes or extrapolating beyond historical yield ranges.",
    },
]

def get_model_cards_df() -> pd.DataFrame:
    return pd.DataFrame(MODEL_ECONOMIC_CARDS)
