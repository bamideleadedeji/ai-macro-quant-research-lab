import numpy as np
import pandas as pd
from validation.calibration import decompose_forecast_mse, bootstrap_rmse_gain_ci
from explainability.feature_importance import evaluate_feature_importance_stability
from models.machine_learning.ridge import RidgeMacroForecaster
from governance.model_registry import evaluate_model_governance

def test_mse_decomposition_rmse_ci_xai_stability_and_inventory():
    rng = np.random.default_rng(91)
    idx = pd.date_range("2025-01-01", periods=100, freq="B")
    y = pd.Series(4.0 + np.cumsum(rng.normal(0, 0.03, 100)), index=idx)
    b = y.shift(1).fillna(4.0)
    c = b + rng.normal(0, 0.01, 100)

    mse_d = decompose_forecast_mse(y, c)
    assert {"mse", "bias_sq", "var_mismatch", "noise_cov_term"}.issubset(mse_d.keys())

    gain, lo, hi = bootstrap_rmse_gain_ci(y, b, c, n_boot=200)
    assert lo <= gain <= hi

    X = pd.DataFrame({"dgs10_level": y, "ns_slope": rng.normal(0.2, 0.05, 100)}, index=idx)
    stab = evaluate_feature_importance_stability(lambda: RidgeMacroForecaster(target_level_col="dgs10_level"), X, y.shift(-1), n_repeats=2)
    assert len(stab) == 2 and "Importance_Drift" in stab.columns

    lb = pd.DataFrame([{"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.14, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False}])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    assert {"Inventory_Role", "Model_Owner", "Review_Frequency", "Retirement_Trigger"}.issubset(gov.columns)
