import pandas as pd


class AlfredPointInTimeEngine:
    """
    Enforces institutional point-in-time vintage integrity:
    At any query timestamp `as_of_date`, only observations with `release_date <= as_of_date`
    are visible, and for revised series, only the latest vintage known on or before `as_of_date` is returned.
    """

    REQUIRED_COLS = {"series_id", "observation_date", "release_date", "value"}

    def __init__(self, vintage_df: pd.DataFrame):
        missing = self.REQUIRED_COLS - set(vintage_df.columns)
        if missing:
            raise ValueError(f"Vintage dataset missing required columns: {sorted(missing)}")
        work = vintage_df.copy()
        work["observation_date"] = pd.to_datetime(work["observation_date"])
        work["release_date"] = pd.to_datetime(work["release_date"])
        work["value"] = pd.to_numeric(work["value"], errors="coerce")
        self._data = work.dropna(subset=["observation_date", "release_date", "value"]).sort_values(
            ["series_id", "observation_date", "release_date"]
        ).reset_index(drop=True)

    def get_snapshot_as_of(self, as_of_date: str | pd.Timestamp) -> pd.DataFrame:
        cutoff = pd.to_datetime(as_of_date)
        visible = self._data[self._data["release_date"] <= cutoff].copy()
        if visible.empty:
            return pd.DataFrame(columns=["series_id", "observation_date", "release_date", "value"])
        latest_vintage = (
            visible.sort_values("release_date")
            .groupby(["series_id", "observation_date"], as_index=False)
            .last()
        )
        return latest_vintage.sort_values(["series_id", "observation_date"]).reset_index(drop=True)

    def build_as_of_panel(self, as_of_date: str | pd.Timestamp, freq: str = "B") -> pd.DataFrame:
        cutoff = pd.to_datetime(as_of_date)
        snap = self.get_snapshot_as_of(cutoff)
        if snap.empty:
            return pd.DataFrame()
        known_by_release = (
            snap.sort_values(["release_date", "observation_date"])
            .groupby(["release_date", "series_id"], as_index=False)["value"]
            .last()
        )
        wide = known_by_release.pivot(index="release_date", columns="series_id", values="value").sort_index()
        idx = pd.date_range(start=wide.index.min(), end=cutoff, freq=freq)
        panel = wide.reindex(idx).ffill().dropna(how="all")
        panel.index.name = "as_of_date"
        return panel
