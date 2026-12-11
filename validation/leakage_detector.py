import pandas as pd


class LeakageViolationError(AssertionError):
    pass


def audit_point_in_time_snapshot(snapshot_df: pd.DataFrame, as_of_date: str | pd.Timestamp) -> dict:
    """Verifies that zero records in a snapshot have release_date > as_of_date."""
    cutoff = pd.to_datetime(as_of_date)
    if snapshot_df.empty:
        return {"passed": True, "violations": 0, "as_of_date": str(cutoff.date())}

    rel_dates = pd.to_datetime(snapshot_df["release_date"])
    future_mask = rel_dates > cutoff
    violations = int(future_mask.sum())
    if violations > 0:
        raise LeakageViolationError(
            f"LOOK-AHEAD LEAKAGE DETECTED: {violations} rows have release_date > {cutoff.date()}"
        )
    return {"passed": True, "violations": 0, "as_of_date": str(cutoff.date())}


def audit_feature_causality(
    raw_vintages: pd.DataFrame,
    feature_builder_fn,
    early_as_of: str,
    later_as_of: str,
    engine_cls,
) -> dict:
    """Prefix-Invariance (Causality) Test."""
    eng_early = engine_cls(raw_vintages)
    eng_later = engine_cls(raw_vintages)

    panel_early = eng_early.build_as_of_panel(early_as_of)
    panel_later = eng_later.build_as_of_panel(later_as_of)

    feats_early = feature_builder_fn(panel_early)
    feats_later = feature_builder_fn(panel_later).loc[: pd.to_datetime(early_as_of)]

    common_idx = feats_early.index.intersection(feats_later.index)
    pd.testing.assert_frame_equal(
        feats_early.loc[common_idx],
        feats_later.loc[common_idx],
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )
    return {"passed": True, "checked_rows": len(common_idx), "cutoff": early_as_of}
