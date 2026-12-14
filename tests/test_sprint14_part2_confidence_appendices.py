import pandas as pd
from governance.model_registry import evaluate_model_governance
from reporting.research_memo import generate_institutional_research_memo

def test_research_confidence_and_technical_appendices():
    lb = pd.DataFrame([
        {"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.1474, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "RMSE": 0.1449, "Coverage_90pct": 0.88, "DM_Stat_vs_RW": -0.25, "DM_p_value": 0.78, "Beats_RW_5pct": False},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    memo = generate_institutional_research_memo("EXP_V1_1", "2026-12-14", lb, {}, gov)
    assert "RESEARCH CONFIDENCE & 7-LEVEL RESEARCH MATURITY SCALE" in memo
    assert "TECHNICAL APPENDICES" in memo
    assert "Appendix A - Statistical Test & Relative Improvement Formula:" in memo
    assert "Appendix D - Research Notes Timeline:" in memo
