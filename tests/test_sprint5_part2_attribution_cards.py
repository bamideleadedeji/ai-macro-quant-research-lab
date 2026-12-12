import numpy as np
import pandas as pd
from portfolio.attribution import decompose_portfolio_attribution
from models.model_cards import get_model_cards_df

def test_portfolio_attribution_reconciles_and_model_cards():
    idx = pd.date_range("2025-01-01", periods=40, freq="B")
    cols = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    weights = pd.DataFrame([[0.40, 0.25, 0.15, 0.10, 0.10]] * 40, index=idx, columns=cols)
    rng = np.random.default_rng(21)
    rets = pd.DataFrame(rng.normal(0.0004, 0.006, size=(40, 5)), index=idx, columns=cols)

    attr = decompose_portfolio_attribution(weights, rets, cost_bps=5.0)
    parts_sum = attr.iloc[:4]["Cumulative_Return_Pct"].sum()
    total_val = attr.iloc[4]["Cumulative_Return_Pct"]
    assert np.isclose(parts_sum, total_val, atol=1e-2)

    cards = get_model_cards_df()
    assert len(cards) == 7
    assert {"Model", "Economic_Hypothesis", "Core_Assumptions", "When_It_Outperforms", "When_It_Fails"}.issubset(cards.columns)
