import pandas as pd
from data.ingestion.fred_client import fetch_fred_series

TREASURY_CURVE_SERIES = {
    "DGS1MO": 1,
    "DGS3MO": 1,
    "DGS6MO": 1,
    "DGS1": 1,
    "DGS2": 1,
    "DGS5": 1,
    "DGS10": 1,
    "DGS30": 1,
}


def fetch_treasury_yield_curve(start_date: str = "2005-01-01") -> pd.DataFrame:
    """Builds a point-in-time multi-maturity US Treasury yield panel."""
    frames = []
    for sid, lag in TREASURY_CURVE_SERIES.items():
        s_df = fetch_fred_series(sid, start_date=start_date, publication_lag_days=lag)
        frames.append(s_df)
    return pd.concat(frames, ignore_index=True)
