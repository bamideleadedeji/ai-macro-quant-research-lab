import numpy as np
import pandas as pd
from portfolio.transaction_costs import run_net_of_cost_backtest
from portfolio.optimization import compare_forecast_combinations

def test_expanded_portfolio_metrics_and_ensemble_comparison():
    idx = pd.date_range("2025-01-01", periods=50, freq="B")
    cols = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    w = pd.DataFrame([[0.45, 0.20, 0.15, 0.10, 0.10]] * 50, index=idx, columns=cols)
    rng = np.random.default_rng(19)
    rets = pd.DataFrame(rng.normal(0.0004, 0.007, size=(50, 5)), index=idx, columns=cols)

    _, summ = run_net_of_cost_backtest(w, rets, cost_bps=5.0)
    st = summ["strategy"]
    assert {"ulcer_index", "hit_ratio_pct", "tracking_error_pct", "information_ratio"}.issubset(st.keys())

    y_true = pd.Series(4.10 + rng.normal(0, 0.05, 50), index=idx)
    p1 = pd.DataFrame({"y_pred": np.full(50, 4.10), "lower": np.full(50, 3.95), "upper": np.full(50, 4.25)}, index=idx)
    p2 = pd.DataFrame({"y_pred": np.full(50, 4.12), "lower": np.full(50, 3.97), "upper": np.full(50, 4.27)}, index=idx)
    lb = pd.DataFrame([{"Model": "M1", "CRPS": 0.04, "RMSE": 0.08}, {"Model": "M2", "CRPS": 0.06, "RMSE": 0.10}])
    comp = compare_forecast_combinations(y_true, {"M1": p1, "M2": p2}, lb, top_k=2)
    assert len(comp) == 3
    assert set(comp["Combination_Method"]) == {"Equal_Weight_Ensemble", "Inverse_CRPS_Ensemble", "Bayesian_Model_Avg_BMA"}
