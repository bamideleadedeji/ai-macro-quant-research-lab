import numpy as np
import pandas as pd
from portfolio.allocation import generate_validated_weights
from portfolio.transaction_costs import run_net_of_cost_backtest
from models.machine_learning.ridge import RidgeMacroForecaster
from explainability.feature_importance import compute_permutation_importance

def test_validated_portfolio_allocation_and_costs():
    idx = pd.date_range("2026-01-01", periods=60, freq="B")
    regimes = pd.Series(["GOLDILOCKS_DISINFLATION"] * 30 + ["STAGFLATION_PRESSURE"] * 30, index=idx)
    dy_fc = pd.Series(np.linspace(-0.20, 0.20, 60), index=idx)

    # Unvalidated forecasts must revert to neutral 60/40
    w_unval = generate_validated_weights(regimes, dy_fc, forecast_validated=False)
    assert np.allclose(w_unval["SPY"], 0.60)

    # Validated forecasts tilt dynamically and sum to 1.0
    w_val = generate_validated_weights(regimes, dy_fc, forecast_validated=True)
    assert np.allclose(w_val.sum(axis=1), 1.0)

    rng = np.random.default_rng(7)
    rets = pd.DataFrame(rng.normal(0.0003, 0.008, size=(60, 5)), index=idx, columns=["SPY", "TLT", "IEF", "SHY", "GLD"])
    curve, summary = run_net_of_cost_backtest(w_val, rets, cost_bps=5.0)
    assert len(curve) == 60
    assert {"sharpe", "sortino", "calmar", "max_dd_pct"}.issubset(summary["strategy"].keys())

def test_permutation_feature_importance():
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-01-01", periods=80, freq="B")
    X = pd.DataFrame({
        "dgs10_level": np.linspace(4.0, 4.5, 80),
        "term_spread_10y2y": rng.normal(0.2, 0.1, 80),
        "noise_col": rng.normal(0.0, 1.0, 80),
    }, index=idx)
    y = X["dgs10_level"] + 0.35 * X["term_spread_10y2y"] + rng.normal(0, 0.01, 80)

    model = RidgeMacroForecaster(target_level_col="dgs10_level").fit(X.iloc[:50], y.iloc[:50])
    imp = compute_permutation_importance(model, X.iloc[50:], y.iloc[50:], n_repeats=5)
    assert imp.iloc[0]["Feature"] == "term_spread_10y2y"
