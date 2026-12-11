import numpy as np
import pandas as pd
from economics.yield_curve import extract_nelson_siegel_factors
from economics.economic_regimes import classify_macro_regimes
from models.baseline.random_walk import RandomWalkForecaster
from models.baseline.arima import ARIMAForecaster
from models.econometric.gjr_garch import GJRGARCHForecaster
from models.machine_learning.ridge import RidgeMacroForecaster
from models.machine_learning.lightgbm import GBDTMacroForecaster
from validation.walk_forward import run_walk_forward_validation

def _synthetic_macro_panel(n_days: int = 220) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2025-01-01", periods=n_days, freq="B")
    t = np.arange(n_days)
    dgs10 = 4.10 + 0.25 * np.sin(t / 25.0) + np.cumsum(rng.normal(0, 0.02, n_days))
    dgs2 = dgs10 - (0.35 + 0.15 * np.cos(t / 30.0))
    dgs5 = 0.5 * (dgs2 + dgs10) + 0.05
    dgs3m = dgs2 - 0.10
    vix = 18.0 + 4.0 * np.sin(t / 18.0) + rng.normal(0, 0.8, n_days)

    panel = pd.DataFrame({
        "DGS3MO": dgs3m,
        "DGS2": dgs2,
        "DGS5": dgs5,
        "DGS10": dgs10,
        "VIXCLS": vix,
    }, index=idx)
    panel["dgs10_level"] = panel["DGS10"]
    panel["dgs10_chg_5d"] = panel["DGS10"].diff(5)
    panel["term_spread_10y2y"] = panel["DGS10"] - panel["DGS2"]
    panel["term_spread_chg_21d"] = panel["term_spread_10y2y"].diff(21)
    panel["vix_zscore_63d"] = (panel["VIXCLS"] - panel["VIXCLS"].rolling(63, min_periods=10).mean()) / panel["VIXCLS"].rolling(63, min_periods=10).std()
    return panel.bfill()

def test_nelson_siegel_and_macro_regimes():
    panel = _synthetic_macro_panel(120)
    ns = extract_nelson_siegel_factors(panel)
    assert {"ns_level", "ns_slope", "ns_curvature"}.issubset(ns.columns)
    assert ns["ns_level"].isna().sum() == 0

    regimes = classify_macro_regimes(panel)
    assert "macro_regime" in regimes.columns
    assert "recession_prob_12m" in regimes.columns
    assert regimes["recession_prob_12m"].between(0.0, 1.0).all()

def test_walk_forward_challenger_horse_race():
    panel = _synthetic_macro_panel(220)
    ns = extract_nelson_siegel_factors(panel)
    X = pd.concat([panel[["dgs10_level", "dgs10_chg_5d", "term_spread_10y2y", "vix_zscore_63d"]], ns], axis=1)
    horizon = 5
    y_future = panel["DGS10"].shift(-horizon)

    models = [
        RandomWalkForecaster("dgs10_level"),
        ARIMAForecaster(target_level_col="dgs10_level"),
        GJRGARCHForecaster(target_level_col="dgs10_level"),
        RidgeMacroForecaster(target_level_col="dgs10_level"),
        GBDTMacroForecaster(target_level_col="dgs10_level"),
    ]

    oos_preds, leaderboard = run_walk_forward_validation(
        X=X, y_future=y_future, models=models, min_train_size=90, step_size=15, horizon=horizon
    )
    assert len(leaderboard) == 5
    assert (leaderboard["OOS_Samples"] > 40).all()
    assert {"RMSE", "MAE", "Coverage_90pct", "DM_Stat_vs_RW", "DM_p_value"}.issubset(leaderboard.columns)
