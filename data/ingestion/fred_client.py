from io import StringIO
import pandas as pd
import requests

FRED_CSV_BASE = "https://stlouisfed.org"


def fetch_fred_series(
    series_id: str,
    start_date: str = "2000-01-01",
    publication_lag_days: int = 1,
    timeout: int = 15,
) -> pd.DataFrame:
    """Fetches official FRED series via zero-API-key CSV endpoint and assigns conservative release_date."""
    params = {"id": series_id.upper()}
    resp = requests.get(FRED_CSV_BASE, params=params, timeout=timeout, headers={"User-Agent": "AI-Macro-Quant-Lab/1.0"})
    resp.raise_for_status()

    df = pd.read_csv(StringIO(resp.text))
    date_col = df.columns[0]
    val_col = df.columns[1]
    df = df.rename(columns={date_col: "observation_date", val_col: "value"})
    df["observation_date"] = pd.to_datetime(df["observation_date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["observation_date", "value"]).copy()
    df = df[df["observation_date"] >= pd.to_datetime(start_date)].reset_index(drop=True)

    df["series_id"] = series_id.upper()
    df["release_date"] = df["observation_date"] + pd.to_timedelta(int(publication_lag_days), unit="D")
    return df[["series_id", "observation_date", "release_date", "value"]]
