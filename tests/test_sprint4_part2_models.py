import numpy as np
import pandas as pd
from models.baseline.var import VARMacroForecaster
from models.econometric.kalman_state_space import KalmanStateSpaceForecaster
from validation.walk_forward import run_walk_forward_validation

def test_var_granger_and_kalman_state_space():
    rng = np.random.default_rng(101)
    idx = pd.date_range("2025-01-01", periods=160, freq="B")
    dgs2 = pd.Series(3.80 + np.cumsum(rng.normal(0, 0.02, 160)), index=idx)
    dgs10 = pd.Series(4.10 + 0.7 * (dgs2 - 3.80) + np.cumsum(rng.normal(0, 0.015, 160)), index=idx)
    X = pd.DataFrame({
        "dgs10_level": dgs10,
        "dgs2_level": dgs2,
        "term_spread_10y2y": dgs10 - dgs2,
    }, index=idx)
    y_future = dgs10.shift(-5)

    var_m = VARMacroForecaster(maxlags=2, target_level_col="dgs10_level").fit(X.iloc[:100], y_future.iloc[:100])
    assert isinstance(var_m.granger_pvalues_, dict)

    oos_preds, lb = run_walk_forward_validation(
        X=X,
        y_future=y_future,
        models=[var_m, KalmanStateSpaceForecaster("dgs10_level")],
        benchmark_name="VAR_YieldCurve",
        min_train_size=80,
        step_size=20,
        horizon=5,
    )
    assert len(lb) == 2
    assert (lb["OOS_Samples"] >= 40).all()
