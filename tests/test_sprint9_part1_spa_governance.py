import numpy as np
import pandas as pd
from validation.spa_reality_check import hansen_spa_test
from governance.model_registry import evaluate_model_governance, select_research_and_production_winners
from reporting.research_memo import generate_institutional_research_memo

def test_hansen_spa_and_research_vs_production_winner():
    rng = np.random.default_rng(88)
    idx = pd.date_range("2025-01-01", periods=80, freq="B")
    y_true = pd.Series(4.0 + np.cumsum(rng.normal(0, 0.04, 80)), index=idx)
    rw = pd.DataFrame({"y_pred": y_true.shift(1).fillna(4.0)}, index=idx)
    kal = pd.DataFrame({"y_pred": y_true.shift(1).fillna(4.0) + rng.normal(0, 0.005, 80)}, index=idx)

    spa = hansen_spa_test(y_true, {"RandomWalk": rw, "Kalman_StateSpace": kal}, n_bootstrap=100)
    assert "spa_stat" in spa and "spa_p_value" in spa

    lb = pd.DataFrame([
        {"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.1474, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "RMSE": 0.1449, "Coverage_90pct": 0.88, "DM_Stat_vs_RW": -0.25, "DM_p_value": 0.78, "Beats_RW_5pct": False},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    winners = select_research_and_production_winners(lb, gov)
    assert winners["research_winner"] == "Kalman_StateSpace"
    assert winners["production_winner"] == "RandomWalk"

    memo = generate_institutional_research_memo("EXP_001", "2026-12-13", lb, {}, gov, spa_summary=spa)
    assert "Research Winner   : Kalman_StateSpace" in memo
    assert "Production Winner : RandomWalk" in memo
    assert "2. ECONOMIC INTERPRETATION" in memo
