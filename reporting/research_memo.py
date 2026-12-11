import pandas as pd

def generate_institutional_research_memo(
    experiment_id: str,
    as_of_date: str,
    leaderboard_df: pd.DataFrame,
    portfolio_summary: dict,
    governance_df: pd.DataFrame,
) -> str:
    """Generates a publication-ready institutional quantitative research memorandum."""
    best_row = leaderboard_df.sort_values("RMSE").iloc[0]
    strat = portfolio_summary.get("strategy", {})
    bench = portfolio_summary.get("benchmark_60_40", {})

    lines = [
        "========================================================================",
        "INSTITUTIONAL AI MACRO & YIELD FORECASTING RESEARCH MEMORANDUM",
        "========================================================================",
        f"Experiment ID : {experiment_id}",
        f"As-Of Vintage : {as_of_date} (Strict release_date <= as_of_date enforced)",
        f"Lowest RMSE   : {best_row['Model']} (RMSE={best_row['RMSE']:.4f}, DM p={best_row['DM_p_value']:.4f})",
        "",
        "1. WALK-FORWARD OUT-OF-SAMPLE MODEL LEADERBOARD",
        leaderboard_df.to_string(index=False),
        "",
        "2. NET-OF-COST MACRO REGIME PORTFOLIO ATTRIBUTION (VS. 60/40 BENCHMARK)",
        f"   Strategy   -> AnnRet: {strat.get('ann_return_pct', 0.0):.2f}% | Sharpe: {strat.get('sharpe', 0.0):.2f} | Sortino: {strat.get('sortino', 0.0):.2f} | MaxDD: {strat.get('max_dd_pct', 0.0):.2f}%",
        f"   60/40 Bench-> AnnRet: {bench.get('ann_return_pct', 0.0):.2f}% | Sharpe: {bench.get('sharpe', 0.0):.2f} | Sortino: {bench.get('sortino', 0.0):.2f} | MaxDD: {bench.get('max_dd_pct', 0.0):.2f}%",
        "",
        "3. MODEL GOVERNANCE & PRODUCTION APPROVAL AUDIT",
        governance_df.to_string(index=False),
        "========================================================================",
    ]
    return "
".join(lines)
