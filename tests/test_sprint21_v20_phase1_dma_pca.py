import numpy as np
import pandas as pd
from economics.yield_curve import compute_causal_yield_curve_pca_and_surprises
from models.machine_learning.dynamic_model_averaging import run_recursive_dynamic_model_averaging

def test_v20_phase1_causal_pca_surprises_and_dma():
    rng = np.random.default_rng(108)
    idx = pd.date_range("2025-01-01", periods=80, freq="B")
    d10 = 4.10 + np.cumsum(rng.normal(0, 0.02, 80))
    panel = pd.DataFrame({
        "DGS3MO": d10 - 0.50,
        "DGS2": d10 - 0.35,
        "DGS5": d10 - 0.15,
        "DGS10": d10,
        "DGS30": d10 + 0.25,
        "VIXCLS": 18.0 + rng.normal(0, 1.5, 80),
    }, index=idx)

    pca_df = compute_causal_yield_curve_pca_and_surprises(panel, min_window=30)
    assert {"yc_pc1_level", "yc_pc2_slope", "yc_pc3_curvature", "macro_surprise_index"}.issubset(pca_df.columns)
    assert len(pca_df) == 80

    y_true = pd.Series(d10, index=idx)
    m1 = pd.DataFrame({"y_pred": y_true.shift(1).fillna(4.10), "lower": y_true.shift(1).fillna(4.10) - 0.15, "upper": y_true.shift(1).fillna(4.10) + 0.15}, index=idx)
    m2 = pd.DataFrame({"y_pred": y_true.shift(1).fillna(4.10) + 0.08, "lower": y_true.shift(1).fillna(4.10) - 0.10, "upper": y_true.shift(1).fillna(4.10) + 0.26}, index=idx)

    dma_fc, dma_w = run_recursive_dynamic_model_averaging(y_true, {"M1": m1, "M2": m2}, forgetting_alpha=0.95)
    assert len(dma_fc) == 80
    assert np.allclose(dma_w.sum(axis=1), 1.0, atol=1e-3)
    assert dma_w["M1"].iloc[-1] > dma_w["M2"].iloc[-1]
