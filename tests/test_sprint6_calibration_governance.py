import numpy as np
import pandas as pd
from models.econometric.kalman_state_space import KalmanStateSpaceForecaster
from models.machine_learning.ridge import RidgeMacroForecaster
from validation.calibration import apply_conformal_recalibration, evaluate_interval_calibration
from governance.model_registry import evaluate_model_governance
from explainability.feature_importance import compute_multi_horizon_importance

def test_conformal_calibration_and_ic_governance():
    rng = np.random.default_rng(99)
    idx = pd.date_range("2025-01-01", periods=150, freq="B")
    y_true = pd.Series(4.0 + np.cumsum(rng.normal(0, 0.04, 150)), index=idx)
    y_pred = y_true.shift(1).fillna(4.0)
    raw_df = pd.DataFrame({"y_pred": y_pred, "lower": y_pred - 0.01, "upper": y_pred + 0.01}, index=idx)

    raw_cal = evaluate_interval_calibration(y_true, raw_df, nominal_coverage=0.90)
    assert raw_cal["empirical_coverage"] < 0.30

    recal_df = apply_conformal_recalibration(y_true, raw_df, alpha=0.10, min_calib=25)
    new_cal = evaluate_interval_calibration(y_true, recal_df.iloc[25:], nominal_coverage=0.90)
    assert new_cal["empirical_coverage"] >= 0.80

    lb = pd.DataFrame([
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "Coverage_90pct": 0.19, "DM_p_value": 0.0006, "Beats_RW_5pct": True},
        {"Model": "Kalman_Conformal", "OOS_Samples": 60, "Coverage_90pct": 0.88, "DM_p_value": 0.0006, "Beats_RW_5pct": True},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    assert gov.set_index("Model").loc["Kalman_StateSpace", "Governance_Status"] == "CONDITIONAL_APPROVAL"
    assert gov.set_index("Model").loc["Kalman_Conformal", "Governance_Status"] == "APPROVED"

    X = pd.DataFrame({"dgs10_level": y_true, "macro_slope": rng.normal(0, 0.2, 150)}, index=idx)
    mh = compute_multi_horizon_importance(lambda: RidgeMacroForecaster(target_level_col="dgs10_level"), X, y_true, horizons=[1, 5, 21], n_repeats=3)
    assert {"Feature", "1d", "5d", "21d"}.issubset(mh.columns)
