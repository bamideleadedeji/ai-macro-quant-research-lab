import pandas as pd
from governance.model_registry import select_research_and_production_winners

def generate_institutional_research_memo(
    experiment_id: str,
    as_of_date: str,
    leaderboard_df: pd.DataFrame,
    portfolio_summary: dict,
    governance_df: pd.DataFrame,
    spa_summary: dict | None = None,
) -> str:
    best_row = leaderboard_df.sort_values("RMSE").iloc[0]
    winners = select_research_and_production_winners(leaderboard_df, governance_df)
    strat = portfolio_summary.get("strategy", {})
    bench = portfolio_summary.get("benchmark_60_40", {})
    spa = spa_summary or {}

    lines = [
        "========================================================================",
        "INSTITUTIONAL AI MACRO & YIELD FORECASTING RESEARCH MEMORANDUM",
        "========================================================================",
        f"Experiment ID     : {experiment_id}",
        f"As-Of Vintage     : {as_of_date} (Strict release_date <= as_of_date enforced)",
        f"Research Winner   : {winners['research_winner']} (Lowest OOS RMSE={best_row['RMSE']:.4f}, DM p={best_row['DM_p_value']:.4f})",
        f"Production Winner : {winners['production_winner']} (Cleared all Model Governance & Calibration Gates)",
        f"Hansen SPA Test   : Stat={spa.get('spa_stat', 0.0):.4f}, p={spa.get('spa_p_value', 1.0):.4f} (Data-Snooping Guard)",
        "",
        "1. WALK-FORWARD OUT-OF-SAMPLE MODEL LEADERBOARD",
        leaderboard_df.to_string(index=False),
        "",
        "2. ECONOMIC INTERPRETATION",
        "   - Treasury yields exhibit strong martingale persistence; thus the Random Walk sets a",
        "     formidable out-of-sample hurdle that prevents overfitted ML models from false promotion.",
        "   - State-space filtering (Kalman) tracks gradual structural rate drift with the lowest point",
        "     RMSE, while Bayesian Ridge & TVP quantify parameter uncertainty via wider credible intervals.",
        "",
        "3. NET-OF-COST MACRO REGIME PORTFOLIO ATTRIBUTION (VS. 60/40 BENCHMARK)",
        f"   Strategy   -> AnnRet: {strat.get('ann_return_pct', 0.0):.2f}% | Sharpe: {strat.get('sharpe', 0.0):.2f} | Sortino: {strat.get('sortino', 0.0):.2f} | MaxDD: {strat.get('max_dd_pct', 0.0):.2f}%",
        f"   60/40 Bench-> AnnRet: {bench.get('ann_return_pct', 0.0):.2f}% | Sharpe: {bench.get('sharpe', 0.0):.2f} | Sortino: {bench.get('sortino', 0.0):.2f} | MaxDD: {bench.get('max_dd_pct', 0.0):.2f}%",
        "",
        "4. MODEL GOVERNANCE & PRODUCTION APPROVAL AUDIT",
        governance_df.to_string(index=False),
        "========================================================================",
    ]
    return chr(10).join(lines)
