import pandas as pd
from governance.model_registry import evaluate_model_governance
from reporting.research_memo import generate_institutional_research_memo

def test_v14_research_objective_separated_conclusions_and_ml_explanation():
    lb = pd.DataFrame([
        {"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.1474, "MAE": 0.1120, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "RMSE": 0.1449, "MAE": 0.1102, "Coverage_90pct": 0.88, "DM_Stat_vs_RW": -0.25, "DM_p_value": 0.7830, "Beats_RW_5pct": False},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    memo = generate_institutional_research_memo("EXP_V1_4", "2026-12-14", lb, {}, gov)
    assert "RESEARCH OBJECTIVE" in memo
    assert "SEPARATED RESEARCH VS. PRODUCTION CONCLUSIONS" in memo
    assert "Why Machine Learning (GBDT/Ridge) Underperformed" in memo
    assert "Research challenger not significant vs. RW" in memo
