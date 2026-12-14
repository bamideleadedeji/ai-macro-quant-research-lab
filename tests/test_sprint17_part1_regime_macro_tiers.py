import numpy as np
import pandas as pd
from governance.model_registry import classify_confidence_tier, evaluate_model_governance
from validation.regime_evaluation import build_regime_comparative_scorecard

def test_confidence_tiers_and_regime_macro_context():
    assert classify_confidence_tier(95.0) == "90-100: High Research Quality"
    assert classify_confidence_tier(84.0) == "80-89: Strong Research Quality"
    assert classify_confidence_tier(74.0) == "70-79: Moderate Research Quality"
    assert classify_confidence_tier(60.0) == "Below 70: Low Research Quality"

    lb = pd.DataFrame([{"Model": "RandomWalk", "OOS_Samples": 60, "RMSE": 0.14, "Coverage_90pct": 0.90, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False}])
    gov = evaluate_model_governance(lb, leakage_passed=True)
    assert "Research_Quality_Tier" in gov.columns

    idx = pd.date_range("2025-01-01", periods=20, freq="B")
    y_true = pd.Series(4.10, index=idx)
    rw = pd.DataFrame({"y_pred": np.full(20, 4.10)}, index=idx)
    reg = pd.Series(["GOLDILOCKS_DISINFLATION"] * 20, index=idx)
    ctx = pd.DataFrame({"DGS10": 4.15, "acm_term_premium": 0.25, "fisher_real_yield_10y": 1.75, "recession_prob_12m": 0.18}, index=idx)
    sc = build_regime_comparative_scorecard(y_true, {"RandomWalk": rw}, reg, macro_context=ctx)
    assert {"Avg_10Y_Yield_Pct", "Avg_Term_Prem_Pct", "Avg_Real_Yield_Pct", "Avg_Recession_Prob_Pct"}.issubset(sc.columns)
