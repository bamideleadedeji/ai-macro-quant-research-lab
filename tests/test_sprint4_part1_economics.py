import numpy as np
import pandas as pd
from economics.term_premium import decompose_term_premium
from economics.inflation_model import compute_fisher_real_yield_and_inflation
from economics.transmission_mechanisms import compute_transmission_channels

def test_acm_term_premium_fisher_and_transmission():
    idx = pd.date_range("2025-01-01", periods=100, freq="B")
    dgs2 = pd.Series(np.linspace(3.8, 4.2, 100), index=idx)
    dgs10 = pd.Series(np.linspace(4.1, 4.7, 100), index=idx)
    vix = pd.Series(18.0 + 3.0 * np.sin(np.arange(100) / 10.0), index=idx)

    panel = pd.DataFrame({"DGS2": dgs2, "DGS10": dgs10, "VIXCLS": vix}, index=idx)
    tp = decompose_term_premium(panel)
    assert np.allclose(tp["expected_short_rate_path"] + tp["acm_term_premium"], tp["yield_10y"])

    feats = pd.DataFrame({"dgs10_level": dgs10, "term_spread_10y2y": dgs10 - dgs2}, index=idx)
    fisher = compute_fisher_real_yield_and_inflation(feats)
    assert np.allclose(fisher["fisher_real_yield_10y"] + fisher["expected_inflation_pct"], fisher["nominal_yield_10y"])

    trans = compute_transmission_channels(panel)
    assert {"rate_passthrough_beta_63d", "financial_conditions_stress"}.issubset(trans.columns)
    assert trans["rate_passthrough_beta_63d"].isna().sum() == 0
