import numpy as np
import pandas as pd
from governance.model_registry import evaluate_model_governance
from portfolio.optimization import run_rebalance_frequency_sensitivity

def test_v15_lifecycle_stages_and_rebalance_sensitivity():
    lb = pd.DataFrame([
        {"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.1474, "MAE": 0.1120, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Kalman_StateSpace", "OOS_Samples": 60, "RMSE": 0.1449, "MAE": 0.1102, "Coverage_90pct": 0.88, "DM_Stat_vs_RW": -0.25, "DM_p_value": 0.7830, "Beats_RW_5pct": False},
    ])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    assert gov[gov["Model"] == "RandomWalk"].iloc[0]["Model_Lifecycle"] == "Production Benchmark"
    assert gov[gov["Model"] == "Kalman_StateSpace"].iloc[0]["Model_Lifecycle"] == "Research Candidate"

    idx = pd.date_range("2025-01-01", periods=50, freq="B")
    cols = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    w = pd.DataFrame([[0.40, 0.20, 0.15, 0.15, 0.10]] * 50, index=idx, columns=cols)
    rng = np.random.default_rng(77)
    rets = pd.DataFrame(rng.normal(0.0004, 0.007, size=(50, 5)), index=idx, columns=cols)
    rb = run_rebalance_frequency_sensitivity(w, rets, cost_bps=5.0)
    assert len(rb) == 3 and set(rb["Rebalance_Schedule"]) == {"Daily (1d)", "Weekly (5d)", "Monthly (21d)"}
