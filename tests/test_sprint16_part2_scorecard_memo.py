import pandas as pd
from governance.model_registry import evaluate_model_governance
from reporting.research_memo import generate_institutional_research_memo

def test_15_sec_scorecard_evidence_matrix_and_maturity():
    lb = pd.DataFrame([
        {"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.1474, "MAE": 0.1120, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "RMSE": 0.1449, "MAE": 0.1102, "Coverage_90pct": 0.88, "DM_Stat_vs_RW": -0.25, "DM_p_value": 0.78, "Beats_RW_5pct": False},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    memo = generate_institutional_research_memo("EXP_V1_3", "2026-12-14", lb, {}, gov)
    assert "INSTITUTIONAL SCORECARD (15-SECOND INVESTMENT COMMITTEE BRIEF)" in memo
    assert "MULTI-CRITERIA IC EVIDENCE MATRIX" in memo
    assert "L7 Production Ready" in memo
    assert "7. ACADEMIC BENCHMARK LITERATURE" in memo
