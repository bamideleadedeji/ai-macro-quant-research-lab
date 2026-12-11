import sqlite3
import pandas as pd


class PointInTimeStore:
    """Deterministic SQLite storage for multi-vintage macro observations."""

    def __init__(self, db_path: str = "data/storage/macro_pit.sqlite"):
        self.db_path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS macro_vintages (
                    series_id TEXT NOT NULL,
                    observation_date TEXT NOT NULL,
                    release_date TEXT NOT NULL,
                    value REAL NOT NULL,
                    PRIMARY KEY (series_id, observation_date, release_date)
                )
            """)

    def upsert_vintages(self, df: pd.DataFrame) -> int:
        work = df.copy()
        work["observation_date"] = pd.to_datetime(work["observation_date"]).dt.strftime("%Y-%m-%d")
        work["release_date"] = pd.to_datetime(work["release_date"]).dt.strftime("%Y-%m-%d")
        rows = list(work[["series_id", "observation_date", "release_date", "value"]].itertuples(index=False, name=None))
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO macro_vintages (series_id, observation_date, release_date, value) VALUES (?, ?, ?, ?)",
                rows,
            )
        return len(rows)

    def load_all_vintages(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query("SELECT series_id, observation_date, release_date, value FROM macro_vintages", conn)
        df["observation_date"] = pd.to_datetime(df["observation_date"])
        df["release_date"] = pd.to_datetime(df["release_date"])
        return df
