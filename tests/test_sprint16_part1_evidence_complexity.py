import pandas as pd
from governance.model_registry import evaluate_model_governance, build_model_complexity_table, build_evidence_matrix

def test_complexity_table_and_evidence_matrix():
    lb = pd.DataFrame([
        {"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.1474, "MAE": 0.1120, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "RMSE": 0.1449, "MAE": 0.1102, "Coverage_90pct": 0.88, "DM_Stat_vs_RW": -0.25, "DM_p_value": 0.78, "Beats_RW_5pct": False},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    comp = build_model_complexity_table(lb)
    assert len(comp) == 2 and "Complexity_Score" in comp.columns
    ev = build_evidence_matrix(lb, gov, spa_summary={"survives_data_snooping_5pct": False})
    assert len(ev) == 6
    assert ev.iloc[5]["RandomWalk"] == "Production Benchmark"
