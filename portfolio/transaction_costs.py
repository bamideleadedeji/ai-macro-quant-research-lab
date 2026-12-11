import numpy as np
import pandas as pd

def run_net_of_cost_backtest(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    cost_bps: float = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Simulates causal T+1 execution with turnover transaction costs & institutional risk metrics
    (Sharpe, Sortino, Calmar, Max Drawdown) compared against a static 60/40 SPY/IEF benchmark.
    """
    common = weights.index.intersection(asset_returns.index)
    W = weights.loc[common].fillna(0.0)
    R = asset_returns.loc[common, W.columns].fillna(0.0)

    # Causal lag: weights decided at close `t` earn returns at `t+1`
    W_exec = W.shift(1).fillna(W.iloc[0])
    turnover = W_exec.diff().abs().sum(axis=1).fillna(0.0)
    tc = turnover * (float(cost_bps) / 10000.0)

    gross_ret = (W_exec * R).sum(axis=1)
    net_ret = gross_ret - tc
    bench_ret = 0.60 * R.get("SPY", 0.0) + 0.40 * R.get("IEF", 0.0)

    eq_strat = (1.0 + net_ret).cumprod()
    eq_bench = (1.0 + bench_ret).cumprod()

    def _metrics(r: pd.Series, eq: pd.Series) -> dict:
        ann_ret = float((1.0 + r.mean()) ** 252 - 1.0)
        ann_vol = float(r.std(ddof=1) * np.sqrt(252))
        downside = r[r < 0].std(ddof=1) * np.sqrt(252)
        sharpe = (ann_ret / ann_vol) if ann_vol > 1e-8 else 0.0
        sortino = (ann_ret / downside) if (pd.notna(downside) and downside > 1e-8) else 0.0
        dd = (eq / eq.cummax()) - 1.0
        max_dd = float(abs(dd.min()))
        calmar = (ann_ret / max_dd) if max_dd > 1e-8 else 0.0
        return {
            "ann_return_pct": round(ann_ret * 100.0, 2),
            "ann_vol_pct": round(ann_vol * 100.0, 2),
            "sharpe": round(sharpe, 2),
            "sortino": round(sortino, 2),
            "calmar": round(calmar, 2),
            "max_dd_pct": round(max_dd * 100.0, 2),
        }

    summary = {
        "strategy": _metrics(net_ret, eq_strat),
        "benchmark_60_40": _metrics(bench_ret, eq_bench),
        "avg_daily_turnover_pct": round(float(turnover.mean() * 100.0), 2),
    }
    curve = pd.DataFrame({"Strategy_Equity": eq_strat, "Benchmark_60_40": eq_bench, "Net_Return": net_ret}, index=common)
    return curve, summary
