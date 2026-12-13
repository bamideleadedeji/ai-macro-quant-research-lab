import numpy as np
import pandas as pd

def run_net_of_cost_backtest(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    cost_bps: float = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Institutional net-of-cost backtest computing Annual Return, Volatility, Sharpe, Sortino,
    Calmar, Max Drawdown, Ulcer Index, Tracking Error, Information Ratio & Hit Ratio vs 60/40.
    """
    common = weights.index.intersection(asset_returns.index)
    W = weights.loc[common].fillna(0.0)
    R = asset_returns.loc[common, W.columns].fillna(0.0)

    W_exec = W.shift(1).fillna(W.iloc[0])
    turnover = W_exec.diff().abs().sum(axis=1).fillna(0.0)
    tc = turnover * (float(cost_bps) / 10000.0)

    gross_ret = (W_exec * R).sum(axis=1)
    net_ret = gross_ret - tc
    bench_ret = 0.60 * R.get("SPY", 0.0) + 0.40 * R.get("IEF", 0.0)
    active_ret = net_ret - bench_ret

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
        ulcer_idx = float(np.sqrt(np.mean((dd * 100.0) ** 2)))
        calmar = (ann_ret / max_dd) if max_dd > 1e-8 else 0.0
        hit_ratio = float((r > 0).mean() * 100.0)
        return {
            "ann_return_pct": round(ann_ret * 100.0, 2),
            "ann_vol_pct": round(ann_vol * 100.0, 2),
            "sharpe": round(sharpe, 2),
            "sortino": round(sortino, 2),
            "calmar": round(calmar, 2),
            "max_dd_pct": round(max_dd * 100.0, 2),
            "ulcer_index": round(ulcer_idx, 2),
            "hit_ratio_pct": round(hit_ratio, 1),
        }

    tracking_err = float(active_ret.std(ddof=1) * np.sqrt(252))
    ann_active = float(active_ret.mean() * 252)
    info_ratio = (ann_active / tracking_err) if tracking_err > 1e-8 else 0.0

    strat_m = _metrics(net_ret, eq_strat)
    strat_m["tracking_error_pct"] = round(tracking_err * 100.0, 2)
    strat_m["information_ratio"] = round(info_ratio, 2)

    summary = {
        "strategy": strat_m,
        "benchmark_60_40": _metrics(bench_ret, eq_bench),
        "avg_daily_turnover_pct": round(float(turnover.mean() * 100.0), 2),
    }
    curve = pd.DataFrame({
        "Strategy_Equity": eq_strat,
        "Benchmark_60_40": eq_bench,
        "Net_Return": net_ret,
        "Rolling_Vol_21d": net_ret.rolling(21, min_periods=5).std(ddof=1) * np.sqrt(252) * 100.0,
    }, index=common)
    return curve, summary
