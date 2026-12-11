import pandas as pd
from experiments.experiment_logger import compute_config_hash, log_experiment_run
from governance.model_registry import evaluate_model_governance
from reporting.research_memo import generate_institutional_research_memo

def test_governance_and_research_memo_pipeline(tmp_path):
    cfg = {"experiment_id": "EXP_001", "seed": 42}
    assert len(compute_config_hash(cfg)) == 12

    lb = pd.DataFrame([
        {"Model": "RandomWalk", "Family": "baseline", "OOS_Samples": 60, "RMSE": 0.18, "MAE": 0.14, "Coverage_90pct": 0.88, "Interval_Width": 0.50, "DM_Stat_vs_RW": 0.0, "DM_p_value": 1.0, "Beats_RW_5pct": False},
        {"Model": "Ridge_Macro", "Family": "machine_learning", "OOS_Samples": 60, "RMSE": 0.12, "MAE": 0.09, "Coverage_90pct": 0.90, "Interval_Width": 0.42, "DM_Stat_vs_RW": -2.45, "DM_p_value": 0.017, "Beats_RW_5pct": True},
        {"Model": "GBDT_Macro", "Family": "machine_learning", "OOS_Samples": 60, "RMSE": 0.19, "MAE": 0.15, "Coverage_90pct": 0.85, "Interval_Width": 0.48, "DM_Stat_vs_RW": 0.65, "DM_p_value": 0.518, "Beats_RW_5pct": False},
    ])

    log_file = str(tmp_path / "exp_log.json")
    rec = log_experiment_run(log_file, "EXP_001", cfg, lb, leakage_passed=True)
    assert rec["leakage_audit_passed"] is True

    gov = evaluate_model_governance(lb, leakage_passed=True, min_oos_samples=30, min_coverage=0.75)
    ridge_status = gov[gov["Model"] == "Ridge_Macro"].iloc[0]["Governance_Status"]
    gbdt_status = gov[gov["Model"] == "GBDT_Macro"].iloc[0]["Governance_Status"]
    assert ridge_status == "APPROVED"
    assert gbdt_status == "REJECTED_FOR_PRODUCTION"

    memo = generate_institutional_research_memo(
        "EXP_001", "2026-12-11", lb,
        {"strategy": {"ann_return_pct": 11.4, "sharpe": 1.35, "sortino": 1.80, "max_dd_pct": 6.2},
         "benchmark_60_40": {"ann_return_pct": 8.1, "sharpe": 0.92, "sortino": 1.21, "max_dd_pct": 11.5}},
        gov,
    )
    assert "Ridge_Macro" in memo
    assert "APPROVED" in memo
