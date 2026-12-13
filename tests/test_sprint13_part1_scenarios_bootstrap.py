import numpy as np
import pandas as pd
from economics.scenario_engine import simulate_macro_scenarios
from portfolio.transaction_costs import run_net_of_cost_backtest

def test_macro_scenarios_and_portfolio_bootstrap_ci():
    w_dict = {"SPY": 0.40, "TLT": 0.20, "IEF": 0.15, "SHY": 0.15, "GLD": 0.10}
    scen = simulate_macro_scenarios(current_y10=4.25, passthrough_beta=0.65, current_weights=w_dict)
    assert len(scen) == 4
    assert {"Macro_Scenario", "Projected_10Y_Yield_Pct", "Strategy_Impact_Pct", "Excess_Shock_Alpha_Pct"}.issubset(scen.columns)

    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    cols = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    w = pd.DataFrame([[0.45, 0.20, 0.15, 0.10, 0.10]] * 60, index=idx, columns=cols)
    rng = np.random.default_rng(31)
    rets = pd.DataFrame(rng.normal(0.0004, 0.007, size=(60, 5)), index=idx, columns=cols)
    _, summ = run_net_of_cost_backtest(w, rets, cost_bps=5.0)
    st = summ["strategy"]
    assert "sharpe_ci_95" in st and len(st["sharpe_ci_95"]) == 2
    assert st["sharpe_ci_95"][0] <= st["sharpe_ci_95"][1]
