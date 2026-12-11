import numpy as np
import pandas as pd
from scipy.stats import norm

def estimate_recession_probability_estrella(term_spread_10y2y: pd.Series) -> pd.Series:
    """
    Estrella-Mishkin style probit recession probability proxy based on the 10Y-2Y Treasury spread.
    Negative (inverted) term spread elevates 12-month forward recession probability.
    """
    spread = term_spread_10y2y.astype(float)
    z = -0.60 - 0.85 * spread
    prob = pd.Series(norm.cdf(z), index=spread.index, name="recession_prob_12m")
    return prob.clip(0.001, 0.999)

def classify_macro_regimes(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classifies each causal date `t` into one of 4 structural macro regimes using
    growth/yield momentum and inflation/volatility conditions:
      - GOLDILOCKS_DISINFLATION
      - REFLATION_EXPANSION
      - STAGFLATION_PRESSURE
      - DEFLATIONARY_RISK_OFF
    """
    out = pd.DataFrame(index=features_df.index)
    growth_sig = features_df.get("term_spread_chg_21d", pd.Series(0.0, index=features_df.index)).fillna(0.0)
    infl_sig = features_df.get("cpi_3m_ann_pct", features_df.get("dgs10_chg_21d", pd.Series(0.0, index=features_df.index))).fillna(0.0)
    vix_z = features_df.get("vix_zscore_63d", pd.Series(0.0, index=features_df.index)).fillna(0.0)

    regimes = []
    for g, inf, vz in zip(growth_sig, infl_sig, vix_z):
        if vz > 1.25 and g < 0:
            regimes.append("DEFLATIONARY_RISK_OFF")
        elif inf > 2.5 and g <= 0:
            regimes.append("STAGFLATION_PRESSURE")
        elif g > 0 and inf > 2.0:
            regimes.append("REFLATION_EXPANSION")
        else:
            regimes.append("GOLDILOCKS_DISINFLATION")

    out["macro_regime"] = regimes
    if "term_spread_10y2y" in features_df.columns:
        out["recession_prob_12m"] = estimate_recession_probability_estrella(features_df["term_spread_10y2y"])
    return out
