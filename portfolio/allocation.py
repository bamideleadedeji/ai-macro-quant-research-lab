import numpy as np
import pandas as pd

REGIME_BASE_WEIGHTS = {
    "GOLDILOCKS_DISINFLATION": {"SPY": 0.55, "TLT": 0.25, "IEF": 0.10, "SHY": 0.05, "GLD": 0.05},
    "REFLATION_EXPANSION":     {"SPY": 0.50, "TLT": 0.05, "IEF": 0.10, "SHY": 0.15, "GLD": 0.20},
    "STAGFLATION_PRESSURE":    {"SPY": 0.20, "TLT": 0.05, "IEF": 0.10, "SHY": 0.35, "GLD": 0.30},
    "DEFLATIONARY_RISK_OFF":   {"SPY": 0.15, "TLT": 0.40, "IEF": 0.25, "SHY": 0.10, "GLD": 0.10},
}

def generate_validated_weights(
    regimes: pd.Series,
    yield_forecast_chg: pd.Series,
    forecast_validated: bool = True,
) -> pd.DataFrame:
    """
    Institutional Principle #6: Portfolio decisions require statistically validated forecasts.
    If `forecast_validated` is False, falls back strictly to defensive 60/40 neutral weights.
    """
    assets = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    if not forecast_validated:
        neutral = {"SPY": 0.60, "TLT": 0.20, "IEF": 0.20, "SHY": 0.00, "GLD": 0.00}
        return pd.DataFrame([neutral] * len(regimes), index=regimes.index)[assets]

    rows = []
    for dt in regimes.index:
        reg = str(regimes.loc[dt])
        w = dict(REGIME_BASE_WEIGHTS.get(reg, REGIME_BASE_WEIGHTS["GOLDILOCKS_DISINFLATION"]))
        dy = float(yield_forecast_chg.loc[dt]) if dt in yield_forecast_chg.index and pd.notna(yield_forecast_chg.loc[dt]) else 0.0
        # Duration tilt: falling yield forecast -> add TLT from SHY; rising yield forecast -> add SHY from TLT
        tilt = float(np.clip(-dy * 0.25, -0.10, 0.10))
        actual_tilt = min(tilt, w["SHY"]) if tilt > 0 else max(tilt, -w["TLT"])
        w["TLT"] = round(w["TLT"] + actual_tilt, 4)
        w["SHY"] = round(w["SHY"] - actual_tilt, 4)
        rows.append(w)
    return pd.DataFrame(rows, index=regimes.index)[assets]
