"""
Economic Module: Structural Macro Scenario & Policy Rate-Shock Engine
====================================================================
1. Economic Question:
   How do discrete macroeconomic and monetary policy shocks (Fed +200 bps hike,
   +3% inflation surge, +100 bps term-premium widening, or yield-curve inversion)
   propagate into 10Y Treasury yields, real rates, and multi-asset portfolio P&L?

2. Key Equations:
   - Yield Shock Propagation: Delta y_{10Y} = beta_{pass} * Delta r_{policy} + Delta TP + 0.5 * Delta pi^e
   - Duration-Equity P&L Mapping: R_{port, shock} = sum_i w_i * E[r_i | Shock]

3. Academic References:
   - Bernanke, B. S., & Blinder, A. S. (1992). American Economic Review, 82(4), 901-921.
   - Adrian, T., Crump, R. K., & Moench, E. (2013). Journal of Financial Economics, 110(1), 110-138.
"""
import pandas as pd

SCENARIO_DEFINITIONS = {
    "Fed +200 bps Hawkish Tightening": {
        "policy_shock_bps": 200.0,
        "inflation_shock_pct": -0.40,
        "term_premium_shock_bps": 35.0,
        "asset_impacts": {"SPY": -0.095, "TLT": -0.145, "IEF": -0.072, "SHY": 0.012, "GLD": -0.035},
    },
    "Inflation +3.0% Supply Surge": {
        "policy_shock_bps": 125.0,
        "inflation_shock_pct": 3.00,
        "term_premium_shock_bps": 85.0,
        "asset_impacts": {"SPY": -0.110, "TLT": -0.165, "IEF": -0.085, "SHY": 0.008, "GLD": 0.145},
    },
    "Term Premium +100 bps Fiscal Widening": {
        "policy_shock_bps": 25.0,
        "inflation_shock_pct": 0.50,
        "term_premium_shock_bps": 100.0,
        "asset_impacts": {"SPY": -0.055, "TLT": -0.135, "IEF": -0.065, "SHY": 0.005, "GLD": 0.040},
    },
    "Yield Curve Inversion & Flight-to-Safety": {
        "policy_shock_bps": -75.0,
        "inflation_shock_pct": -0.80,
        "term_premium_shock_bps": -45.0,
        "asset_impacts": {"SPY": -0.150, "TLT": 0.125, "IEF": 0.062, "SHY": 0.009, "GLD": 0.055},
    },
}

def simulate_macro_scenarios(
    current_y10: float,
    passthrough_beta: float,
    current_weights: dict[str, float],
) -> pd.DataFrame:
    rows = []
    for name, cfg in SCENARIO_DEFINITIONS.items():
        dy10_bps = (
            float(passthrough_beta) * cfg["policy_shock_bps"]
            + cfg["term_premium_shock_bps"]
            + 50.0 * cfg["inflation_shock_pct"]
        )
        new_y10 = round(float(current_y10) + (dy10_bps / 100.0), 2)
        impacts = cfg["asset_impacts"]
        port_ret = sum(float(current_weights.get(k, 0.0)) * float(impacts.get(k, 0.0)) for k in impacts)
        bench_ret = 0.60 * impacts["SPY"] + 0.40 * impacts["IEF"]
        rows.append({
            "Macro_Scenario": name,
            "Policy_Shock_bps": cfg["policy_shock_bps"],
            "Inflation_Shock_pct": cfg["inflation_shock_pct"],
            "Implied_10Y_Shift_bps": round(dy10_bps, 1),
            "Projected_10Y_Yield_Pct": new_y10,
            "Strategy_Impact_Pct": round(port_ret * 100.0, 2),
            "Bench_60_40_Impact_Pct": round(bench_ret * 100.0, 2),
            "Excess_Shock_Alpha_Pct": round((port_ret - bench_ret) * 100.0, 2),
        })
    return pd.DataFrame(rows)
