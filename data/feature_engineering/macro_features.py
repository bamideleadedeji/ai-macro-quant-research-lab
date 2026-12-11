import numpy as np
import pandas as pd


def build_causal_macro_features(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs strictly causal, backward-looking macro & term-structure features.
    Zero centered windows or negative shifts are permitted.
    """
    if panel.empty:
        return pd.DataFrame(index=panel.index)

    feats = pd.DataFrame(index=panel.index)

    if "DGS10" in panel.columns:
        feats["dgs10_level"] = panel["DGS10"]
        feats["dgs10_chg_5d"] = panel["DGS10"].diff(5)
        feats["dgs10_chg_21d"] = panel["DGS10"].diff(21)
        feats["dgs10_vol_21d"] = panel["DGS10"].diff().rolling(21, min_periods=10).std()

    if "DGS2" in panel.columns:
        feats["dgs2_level"] = panel["DGS2"]
        feats["dgs2_chg_21d"] = panel["DGS2"].diff(21)

    if {"DGS10", "DGS2"}.issubset(panel.columns):
        feats["term_spread_10y2y"] = panel["DGS10"] - panel["DGS2"]
        feats["term_spread_chg_21d"] = feats["term_spread_10y2y"].diff(21)

    if {"DGS10", "DGS2", "DGS5"}.issubset(panel.columns):
        feats["butterfly_2s5s10s"] = 2.0 * panel["DGS5"] - panel["DGS2"] - panel["DGS10"]

    if "CPIAUCSL" in panel.columns:
        feats["cpi_yoy_pct"] = panel["CPIAUCSL"].pct_change(252, fill_method=None) * 100.0
        feats["cpi_3m_ann_pct"] = ((panel["CPIAUCSL"] / panel["CPIAUCSL"].shift(63)) ** 4 - 1.0) * 100.0

    if "PAYEMS" in panel.columns:
        feats["payems_3m_chg"] = panel["PAYEMS"].diff(63)

    if "VIXCLS" in panel.columns:
        feats["vix_level"] = panel["VIXCLS"]
        feats["vix_zscore_63d"] = (
            (panel["VIXCLS"] - panel["VIXCLS"].rolling(63, min_periods=20).mean())
            / panel["VIXCLS"].rolling(63, min_periods=20).std().replace(0.0, np.nan)
        )

    return feats
