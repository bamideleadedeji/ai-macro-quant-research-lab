import numpy as np
import pandas as pd
from portfolio.attribution import decompose_portfolio_attribution
from validation.regime_evaluation import build_regime_comparative_scorecard

def test_economic_alpha_vs_implementation_and_regime_scorecard():
    idx = pd.date_range("2025-01-01", periods=40, freq="B")
    cols = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    w = pd.DataFrame([[0.40, 0.20, 0.15, 0.10, 0.05]] * 40, index=idx, columns=cols)  # 90% invested, 10% cash reserve
    rng = np.random.default_rng(71)
    rets = pd.DataFrame(rng.normal(0.0004, 0.006, size=(40, 5)), index=idx, columns=cols)

    attr = decompose_portfolio_attribution(w, rets, cost_bps=5.0)
    assert set(attr["Category"]) == {"Economic Alpha", "Implementation", "Reconciled Total"}
    assert np.isclose(attr.iloc[:6]["Cumulative_Return_Pct"].sum(), attr.iloc[6]["Cumulative_Return_Pct"], atol=1e-2)

    y_true = pd.Series(4.10 + np.cumsum(rng.normal(0, 0.03, 40)), index=idx)
    rw = pd.DataFrame({"y_pred": y_true.shift(1).fillna(4.10)}, index=idx)
    kal = pd.DataFrame({"y_pred": y_true.shift(1).fillna(4.10) + rng.normal(0, 0.01, 40)}, index=idx)
    regimes = pd.Series(["GOLDILOCKS_DISINFLATION"] * 20 + ["STAGFLATION_PRESSURE"] * 20, index=idx)
    strat_r = pd.Series(rng.normal(0.0005, 0.005, 40), index=idx)

    sc = build_regime_comparative_scorecard(y_true, {"RandomWalk": rw, "Kalman_StateSpace": kal}, regimes, strategy_returns=strat_r)
    assert len(sc) == 2
    assert {"Macro_Regime", "RandomWalk_RMSE", "Kalman_RMSE", "Strategy_Sharpe"}.issubset(sc.columns)
