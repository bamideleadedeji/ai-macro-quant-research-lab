import numpy as np
import pandas as pd


def clean_macro_panel(panel: pd.DataFrame, mad_clip_z: float = 8.0) -> pd.DataFrame:
    """Causal panel cleaning: forward-fills known releases without backward-filling future values."""
    if panel.empty:
        return panel.copy()
    clean = panel.sort_index().copy()
    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.ffill()
    for col in clean.columns:
        s = clean[col].dropna()
        if len(s) > 20:
            med = float(s.median())
            mad = float(np.median(np.abs(s - med)))
            if mad > 0:
                scale = 1.4826 * mad
                clean[col] = clean[col].clip(lower=med - mad_clip_z * scale, upper=med + mad_clip_z * scale)
    return clean
