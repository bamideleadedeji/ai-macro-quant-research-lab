import pandas as pd
from governance.model_registry import evaluate_model_governance
from reporting.research_memo import generate_institutional_research_memo

def test_ic_executive_summary_and_decision_memo():
    lb = pd.DataFrame([
        {"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.1474, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "RMSE": 0.1449, "Coverage_90pct": 0.88, "DM_Stat_vs_RW": -0.25, "DM_p_value": 0.78, "Beats_RW_5pct": False},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    memo = generate_institutional_research_memo("EXP_001", "2026-12-13", lb, {}, gov, spa_summary={"spa_stat": 0.25, "spa_p_value": 0.85, "survives_data_snooping_5pct": False})
    assert "EXECUTIVE SUMMARY" in memo
    assert "INVESTMENT COMMITTEE DECISION" in memo
    assert "[X] APPROVE PRODUCTION BENCHMARK" in memo
