import pandas as pd
from governance.model_registry import evaluate_model_governance
from reporting.research_memo import generate_institutional_research_memo

def test_v17_scientific_vs_operational_governance_and_final_ic_verdict():
    lb = pd.DataFrame([
        {"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.1474, "MAE": 0.1120, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "RMSE": 0.1449, "MAE": 0.1102, "Coverage_90pct": 0.88, "DM_Stat_vs_RW": -0.25, "DM_p_value": 0.7830, "Beats_RW_5pct": False},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    assert {"Scientific_Validation_Score", "Operational_Readiness_Score"}.issubset(gov.columns)
    memo = generate_institutional_research_memo("EXP_V1_7", "2026-12-14", lb, {}, gov)
    assert "Governance Confidence Score)" in memo
    assert "9. FUTURE RESEARCH PRIORITIES" in memo
    assert "FINAL INVESTMENT COMMITTEE RECOMMENDATION" in memo
