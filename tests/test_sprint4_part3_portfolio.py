import numpy as np
import pandas as pd
from portfolio.risk_budget import apply_risk_parity_vol_target
from portfolio.stress_testing import run_macro_stress_tests

def test_risk_parity_and_macro_stress_tests():
    rng = np.random.default_rng(12)
    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    cols = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    base_w = pd.DataFrame([[0.45, 0.25, 0.10, 0.10, 0.10]] * 60, index=idx, columns=cols)
    rets = pd.DataFrame({
        "SPY": rng.normal(0.0004, 0.012, 60),
        "TLT": rng.normal(0.0002, 0.010, 60),
        "IEF": rng.normal(0.0001, 0.005, 60),
        "SHY": rng.normal(0.0001, 0.001, 60),
        "GLD": rng.normal(0.0003, 0.009, 60),
    }, index=idx)

    rp_w = apply_risk_parity_vol_target(base_w, rets, lookback=20, target_ann_vol=0.08)
    assert np.allclose(rp_w.sum(axis=1), 1.0)
    # Higher-vol SPY weight must be scaled down relative to low-vol SHY
    assert rp_w["SPY"].iloc[-1] < base_w["SPY"].iloc[-1]

    stress_df = run_macro_stress_tests(rp_w.iloc[-1].to_dict())
    assert len(stress_df) == 4
    assert {"Macro_Scenario", "Strategy_Return_Pct", "Bench_60_40_Pct", "Relative_Alpha_Pct"}.issubset(stress_df.columns)
