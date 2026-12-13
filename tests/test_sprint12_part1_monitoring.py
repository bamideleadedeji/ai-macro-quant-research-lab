import numpy as np
import pandas as pd
from validation.calibration import CalibrationResult, evaluate_interval_calibration
from validation.monitoring import compute_population_stability_index, evaluate_production_monitoring
from governance.model_registry import GovernanceScorer, GovernanceDecisionEngine, GovernanceReporter

def test_calibration_dataclass_modular_governance_and_psi_monitor():
    rng = np.random.default_rng(64)
    idx = pd.date_range("2025-01-01", periods=80, freq="B")
    y_true = pd.Series(4.0 + np.cumsum(rng.normal(0, 0.03, 80)), index=idx)
    pred_df = pd.DataFrame({
        "y_pred": y_true.shift(1).fillna(4.0),
        "lower": y_true.shift(1).fillna(4.0) - 0.12,
        "upper": y_true.shift(1).fillna(4.0) + 0.12,
    }, index=idx)

    cal = evaluate_interval_calibration(y_true, pred_df)
    assert isinstance(cal, CalibrationResult)
    assert cal.empirical_coverage == cal["empirical_coverage"]

    psi_same = compute_population_stability_index(y_true.iloc[:40].values, y_true.iloc[:40].values)
    assert psi_same < 0.05

    mon = evaluate_production_monitoring(y_true, {"RandomWalk": pred_df}, recent_window=20)
    assert len(mon) == 1
    assert {"Coverage_Drift", "CRPS_Drift", "Forecast_Bias", "Forecast_PSI", "Monitor_Status"}.issubset(mon.columns)

    lb = pd.DataFrame([{"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.14, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False}])
    rep = GovernanceReporter.build_report(lb, True, GovernanceScorer(), GovernanceDecisionEngine())
    assert rep.iloc[0]["Governance_Status"] == "APPROVED"
