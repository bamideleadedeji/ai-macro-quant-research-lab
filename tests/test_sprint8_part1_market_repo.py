from data.ingestion.market_repository import get_market_dataset

def test_market_repository_parquet_and_sha256(tmp_path):
    pq_file = str(tmp_path / "test_market.parquet")
    ds = get_market_dataset(
        tickers=["SPY", "TLT", "IEF", "SHY", "GLD"],
        start_date="2023-01-01",
        end_date="2025-12-31",
        cache_path=pq_file,
        use_live_yahoo=False,
    )
    assert {"prices", "returns", "rolling_vol", "drawdown", "rolling_sharpe", "metadata"}.issubset(ds.keys())
    assert len(ds["metadata"]["checksum_sha256"]) == 64
    assert ds["metadata"]["integrity_audit"]["chronological_sorted"] is True
    assert ds["prices"].isna().sum().sum() == 0

    # Second load reads deterministically from Parquet cache with identical SHA-256 checksum
    ds2 = get_market_dataset(
        tickers=["SPY", "TLT", "IEF", "SHY", "GLD"],
        start_date="2023-01-01",
        end_date="2025-12-31",
        cache_path=pq_file,
        use_live_yahoo=False,
    )
    assert ds2["metadata"]["source"] == "Parquet_Cache"
    assert ds2["metadata"]["checksum_sha256"] == ds["metadata"]["checksum_sha256"]
