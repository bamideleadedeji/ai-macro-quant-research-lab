import numpy as np
import pandas as pd
from governance.model_registry import evaluate_model_governance
from validation.regime_evaluation import evaluate_regime_conditional_performance, evaluate_subperiod_stability

def test_governance_confidence_and_regime_stability():
    lb = pd.DataFrame([
        {"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.16, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "RMSE": 0.145, "Coverage_90pct": 0.88, "DM_Stat_vs_RW": -0.28, "DM_p_value": 0.78, "Beats_RW_5pct": False},
        {"Model": "GBDT_Macro", "OOS_Samples": 60, "RMSE": 0.25, "Coverage_90pct": 0.85, "DM_Stat_vs_RW": 1.40, "DM_p_value": 0.16, "Beats_RW_5pct": False},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    assert "Confidence_Score" in gov.columns
    assert gov.iloc[0]["Model"] == "RandomWalk"
    assert gov.iloc[0]["Confidence_Score"] >= 90.0

    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    y_true = pd.Series(4.0 + np.linspace(0, 0.3, 60), index=idx)
    pdf = pd.DataFrame({"y_pred": y_true - 0.02, "lower": y_true - 0.15, "upper": y_true + 0.15}, index=idx)
    regimes = pd.Series(["GOLDILOCKS_DISINFLATION"] * 30 + ["REFLATION_EXPANSION"] * 30, index=idx)

    reg_df = evaluate_regime_conditional_performance(y_true, {"Kalman_StateSpace": pdf}, regimes)
    assert len(reg_df) == 2

    stab_df = evaluate_subperiod_stability(y_true, {"Kalman_StateSpace": pdf})
    assert stab_df.iloc[0]["Stability_Flag"] == "STABLE"
