import os
import numpy as np
import pandas as pd
from portfolio.transaction_costs import run_net_of_cost_backtest

def test_research_manual_and_tail_capture_metrics():
    assert os.path.exists("research/INSTITUTIONAL_RESEARCH_MANUAL.md")
    manual_txt = open("research/INSTITUTIONAL_RESEARCH_MANUAL.md", encoding="utf-8").read()
    assert "Model Retirement Policy" in manual_txt

    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    cols = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    w = pd.DataFrame([[0.45, 0.20, 0.15, 0.10, 0.10]] * 60, index=idx, columns=cols)
    rng = np.random.default_rng(27)
    rets = pd.DataFrame(rng.normal(0.0004, 0.008, size=(60, 5)), index=idx, columns=cols)
    _, summ = run_net_of_cost_backtest(w, rets, cost_bps=5.0)
    st = summ["strategy"]
    assert {"cvar_95_daily_pct", "upside_capture_pct", "downside_capture_pct", "avg_holding_days"}.issubset(st.keys())
