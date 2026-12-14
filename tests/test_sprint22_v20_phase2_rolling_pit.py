import numpy as np
import pandas as pd
from validation.monitoring import compute_rolling_diagnostics, compute_pit_histogram_diagnostics

def test_v20_phase2_rolling_diagnostics_and_pit_uniformity():
    rng = np.random.default_rng(202)
    idx = pd.date_range("2025-01-01", periods=90, freq="B")
    y = pd.Series(4.0 + np.cumsum(rng.normal(0, 0.03, 90)), index=idx)
    rw = y.shift(1).fillna(4.0)
    pred_df = pd.DataFrame({
        "y_pred": rw + rng.normal(0, 0.01, 90),
        "lower": rw - 0.06,
        "upper": rw + 0.06,
    }, index=idx)

    r_diag = compute_rolling_diagnostics(y, rw, pred_df, window=20)
    assert not r_diag.empty
    assert {"Rolling_RMSE", "Rolling_Coverage_90pct", "Rolling_DM_tStat"}.issubset(r_diag.columns)

    pit_df, pit_sum = compute_pit_histogram_diagnostics(y, pred_df)
    assert len(pit_df) == 10
    assert {"ks_stat", "ks_p_value", "pit_uniform_pass"}.issubset(pit_sum.keys())
