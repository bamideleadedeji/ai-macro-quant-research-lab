import numpy as np
import pandas as pd
from models.econometric.bayesian_tvp import BayesianRidgeModel, TVPModel, ForecastResult
from validation.calibration import compute_gaussian_crps, evaluate_interval_calibration

def test_bayesian_ridge_tvp_and_crps():
    rng = np.random.default_rng(55)
    idx = pd.date_range("2025-01-01", periods=100, freq="B")
    X = pd.DataFrame({
        "dgs10_level": 4.0 + np.cumsum(rng.normal(0, 0.02, 100)),
        "term_spread": rng.normal(0.25, 0.1, 100),
    }, index=idx)
    y = X["dgs10_level"] + 0.15 * X["term_spread"] + rng.normal(0, 0.02, 100)

    br = BayesianRidgeModel(target_level_col="dgs10_level").fit(X.iloc[:70], y.iloc[:70])
    res = br.predict_distribution(X.iloc[70:])
    assert isinstance(res, ForecastResult)
    assert (res.upper95 >= res.upper90).all()
    assert (res.lower95 <= res.lower90).all()
    assert (res.std > 0).all()

    tvp = TVPModel(target_level_col="dgs10_level", decay=0.99).fit(X.iloc[:70], y.iloc[:70])
    iv = tvp.predict_with_intervals(X.iloc[70:])
    cal = evaluate_interval_calibration(y.iloc[70:], iv, nominal_coverage=0.90)
    assert "crps" in cal and cal["crps"] > 0.0
    assert compute_gaussian_crps(np.array([4.0]), np.array([4.0]), np.array([0.1])) < compute_gaussian_crps(np.array([4.0]), np.array([4.5]), np.array([0.1]))
