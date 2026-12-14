import os
from economics.scenario_engine import evaluate_historical_episode_case_studies

def test_historical_crisis_case_studies_and_whitepaper():
    w = {"SPY": 0.40, "TLT": 0.20, "IEF": 0.15, "SHY": 0.15, "GLD": 0.10}
    cs = evaluate_historical_episode_case_studies(w)
    assert len(cs) == 3
    assert "Crisis_Alpha_Pct" in cs.columns
    assert os.path.exists("research/WHITEPAPER_INSTITUTIONAL_MACRO_LAB.md")
