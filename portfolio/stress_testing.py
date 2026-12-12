"""
Portfolio Module: Canonical Macro Regime & Rate-Shock Stress Testing
====================================================================
1. Economic Question:
   How resilient is the current multi-asset allocation under extreme historical macro shocks
   (e.g., 2022 inflation/rate-hike shock, 2008/2020 liquidity flight-to-safety, or stagflation)?

2. Underlying Assumptions:
   - Tail macro shocks induce simultaneous multi-asset repricing across equities, duration,
     short bills, and gold.
   - Linear factor shock attribution provides an interpretable lower-bound stress loss estimate
     for investment committee governance review.

3. Key Equations:
   - Scenario Return: R_{port, s} = sum_{i=1}^N w_i * r_{i, s}

4. Academic References:
   - Jorion, P. (2006). Value at Risk: The New Benchmark for Managing Financial Risk (3rd ed.). McGraw-Hill.
   - Basel Committee on Banking Supervision (2009). Principles for Sound Stress Testing Practices.

5. Why Included:
   Satisfies institutional governance requirements by quantifying tail exposure prior to capital deployment.
"""
import pandas as pd

CANONICAL_MACRO_SHOCKS = {
    "2022 Rate & Inflation Shock (+150bps 10Y)": {"SPY": -0.14, "TLT": -0.18, "IEF": -0.09, "SHY": 0.01, "GLD": -0.02},
    "2020 / 2008 Deflationary Liquidity Crash": {"SPY": -0.22, "TLT": 0.14, "IEF": 0.07, "SHY": 0.01, "GLD": 0.04},
    "1970s Stagflationary Supply Shock":        {"SPY": -0.12, "TLT": -0.11, "IEF": -0.05, "SHY": 0.02, "GLD": 0.16},
    "Goldilocks Disinflation Yield Rally":      {"SPY": 0.11, "TLT": 0.09, "IEF": 0.05, "SHY": 0.01, "GLD": 0.03},
}

def run_macro_stress_tests(current_weights: dict[str, float]) -> pd.DataFrame:
    rows = []
    for scenario, shocks in CANONICAL_MACRO_SHOCKS.items():
        strat_ret = sum(float(current_weights.get(a, 0.0)) * float(shocks.get(a, 0.0)) for a in shocks)
        bench_ret = 0.60 * shocks["SPY"] + 0.40 * shocks["IEF"]
        rows.append({
            "Macro_Scenario": scenario,
            "Strategy_Return_Pct": round(strat_ret * 100.0, 2),
            "Bench_60_40_Pct": round(bench_ret * 100.0, 2),
            "Relative_Alpha_Pct": round((strat_ret - bench_ret) * 100.0, 2),
        })
    return pd.DataFrame(rows)
