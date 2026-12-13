import numpy as np
import pandas as pd
from portfolio.attribution import compute_brinson_attribution

def test_brinson_attribution_reconciles():
    idx = pd.date_range("2025-01-01", periods=30, freq="B")
    cols = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    w = pd.DataFrame([[0.45, 0.20, 0.15, 0.10, 0.10]] * 30, index=idx, columns=cols)
    rng = np.random.default_rng(33)
    rets = pd.DataFrame(rng.normal(0.0003, 0.007, size=(30, 5)), index=idx, columns=cols)
    br = compute_brinson_attribution(w, rets)
    assert len(br) == 4
    assert np.isclose(br.iloc[:3]["Cumulative_Pct"].sum(), br.iloc[3]["Cumulative_Pct"], atol=1e-2)
