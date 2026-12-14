import numpy as np
import pandas as pd
from models.machine_learning.ridge import RidgeMacroForecaster
from explainability.forecast_attribution import decompose_forecast_change, compute_forecast_explainability_timeline
from experiments.experiment_logger import log_experiment_record, query_experiment_registry

def test_forecast_change_attribution_timeline_and_registry(tmp_path):
    rng = np.random.default_rng(44)
    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    X = pd.DataFrame({
        "dgs10_level": 4.10 + np.cumsum(rng.normal(0, 0.02, 60)),
        "ns_slope": rng.normal(0.30, 0.08, 60),
        "acm_term_premium": rng.normal(0.15, 0.05, 60),
    }, index=idx)
    y = X["dgs10_level"] + 0.10 * X["ns_slope"] + rng.normal(0, 0.01, 60)

    rm = RidgeMacroForecaster(target_level_col="dgs10_level").fit(X.iloc[:-2], y.iloc[:-2])
    attr_df = decompose_forecast_change(rm, X)
    assert not attr_df.empty
    assert np.isclose(attr_df.iloc[:-1]["Forecast_Delta_bps"].sum(), attr_df.iloc[-1]["Forecast_Delta_bps"], atol=0.05)

    tl_df = compute_forecast_explainability_timeline(rm, X, lookback_days=15)
    assert len(tl_df) == 15

    reg_file = str(tmp_path / "exp_reg.json")
    log_experiment_record({"experiment_id": "EXP_01", "production_winner": "RandomWalk", "top_confidence": 96.5}, archive_path=reg_file)
    log_experiment_record({"experiment_id": "EXP_02", "production_winner": "Kalman_StateSpace", "top_confidence": 82.0}, archive_path=reg_file)
    res = query_experiment_registry(archive_path=reg_file, production_winner="RandomWalk", min_confidence=90.0)
    assert len(res) == 1 and res.iloc[0]["Experiment_ID"] == "EXP_01"
