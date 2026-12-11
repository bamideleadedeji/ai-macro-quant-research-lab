import pandas as pd
import pytest
from data.point_in_time.alfred_engine import AlfredPointInTimeEngine
from data.cleaning.preprocessor import clean_macro_panel
from data.feature_engineering.macro_features import build_causal_macro_features
from data.storage.pit_store import PointInTimeStore
from validation.leakage_detector import (
    LeakageViolationError,
    audit_point_in_time_snapshot,
    audit_feature_causality,
)


def _sample_revised_vintages() -> pd.DataFrame:
    rows = [
        {"series_id": "PAYEMS", "observation_date": "2026-01-31", "release_date": "2026-02-06", "value": 158000.0},
        {"series_id": "PAYEMS", "observation_date": "2026-01-31", "release_date": "2026-03-06", "value": 158450.0},
        {"series_id": "PAYEMS", "observation_date": "2026-02-28", "release_date": "2026-03-06", "value": 158700.0},
    ]
    for i, dt in enumerate(pd.date_range("2026-01-01", "2026-03-20", freq="B")):
        rows.append({
            "series_id": "DGS10",
            "observation_date": dt.strftime("%Y-%m-%d"),
            "release_date": (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "value": 4.10 + 0.005 * i,
        })
        rows.append({
            "series_id": "DGS2",
            "observation_date": dt.strftime("%Y-%m-%d"),
            "release_date": (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "value": 3.85 + 0.003 * i,
        })
    return pd.DataFrame(rows)


def test_alfred_enforces_point_in_time_revisions():
    vintages = _sample_revised_vintages()
    engine = AlfredPointInTimeEngine(vintages)

    snap_feb = engine.get_snapshot_as_of("2026-02-20")
    payems_feb = snap_feb[snap_feb["series_id"] == "PAYEMS"]
    assert len(payems_feb) == 1
    assert payems_feb.iloc[0]["value"] == 158000.0
    assert audit_point_in_time_snapshot(snap_feb, "2026-02-20")["passed"] is True

    snap_mar = engine.get_snapshot_as_of("2026-03-10")
    payems_mar = snap_mar[(snap_mar["series_id"] == "PAYEMS") & (snap_mar["observation_date"] == "2026-01-31")]
    assert payems_mar.iloc[0]["value"] == 158450.0


def test_leakage_detector_catches_future_contamination():
    vintages = _sample_revised_vintages()
    with pytest.raises(LeakageViolationError):
        audit_point_in_time_snapshot(vintages, "2026-02-15")


def test_sqlite_store_and_causal_feature_invariance(tmp_path):
    vintages = _sample_revised_vintages()
    db_file = str(tmp_path / "test_pit.sqlite")
    store = PointInTimeStore(db_path=db_file)
    inserted = store.upsert_vintages(vintages)
    assert inserted == len(vintages)

    loaded = store.load_all_vintages()
    unrevised = loaded[loaded["series_id"].isin(["DGS10", "DGS2"])]
    res = audit_feature_causality(
        raw_vintages=unrevised,
        feature_builder_fn=lambda p: build_causal_macro_features(clean_macro_panel(p)),
        early_as_of="2026-02-20",
        later_as_of="2026-03-18",
        engine_cls=AlfredPointInTimeEngine,
    )
    assert res["passed"] is True
    assert res["checked_rows"] > 20
