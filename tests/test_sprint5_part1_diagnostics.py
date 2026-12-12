import numpy as np
from validation.forecast_diagnostics import (
    mincer_zarnowitz_test,
    clark_west_test,
    giacomini_white_test,
)

def test_mz_clark_west_and_giacomini_white():
    rng = np.random.default_rng(77)
    n = 120
    y_bench = 4.0 + np.cumsum(rng.normal(0, 0.05, n))
    true_signal = 0.03 * np.sin(np.arange(n) / 8.0)
    y_true = y_bench + true_signal + rng.normal(0, 0.02, n)
    y_model = y_bench + 0.95 * true_signal

    mz = mincer_zarnowitz_test(y_true, y_model)
    assert mz["r_squared"] > 0.85
    assert "joint_f_pvalue" in mz

    cw = clark_west_test(y_true, y_model, y_bench)
    assert cw["cw_stat"] > 1.96
    assert cw["nested_beats_rw_5pct"] is True

    gw = giacomini_white_test(y_true, y_model, y_bench, conditioning_var=true_signal)
    assert "gw_wald_stat" in gw
    assert 0.0 <= gw["p_value"] <= 1.0
