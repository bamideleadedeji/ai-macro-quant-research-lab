import numpy as np
import pandas as pd

def _bootstrap_metric_ci(
    net_ret: pd.Series,
    bench_ret: pd.Series,
    n_boot: int = 1000,
    random_state: int = 42,
) -> dict:
    """Compute 95% block-bootstrap confidence intervals for Sharpe, Annual Return, Max DD & IR."""
    r = net_ret.values
    b = bench_ret.values
    n = len(r)
    if n < 20:
        return {
            "sharpe_ci_95": (0.0, 0.0),
            "ann_ret_ci_95": (0.0, 0.0),
            "max_dd_ci_95": (0.0, 0.0),
            "ir_ci_95": (0.0, 0.0),
        }
    rng = np.random.default_rng(random_state)
    sharpes, rets, mdds, irs = [], [], [], []
    block = 5
    n_blocks = max(1, n // block)
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(n, s + block)) for s in starts])[:n]
        rb = r[idx]
        bb = b[idx]
        ar = float((1.0 + np.mean(rb)) ** 252 - 1.0)
        av = float(np.std(rb, ddof=1) * np.sqrt(252))
        sh = (ar / av) if av > 1e-8 else 0.0
        eq = np.cumprod(1.0 + rb)
        dd = float(np.abs(np.min((eq / np.maximum.accumulate(eq)) - 1.0)))
        act = rb - bb
        te = float(np.std(act, ddof=1) * np.sqrt(252))
        ir = (float(np.mean(act) * 252) / te) if te > 1e-8 else 0.0
        sharpes.append(sh)
        rets.append(ar * 100.0)
        mdds.append(dd * 100.0)
        irs.append(ir)

    def _ci(arr):
        return (round(float(np.quantile(arr, 0.025)), 2), round(float(np.quantile(arr, 0.975)), 2))

    return {
        "sharpe_ci_95": _ci(sharpes),
        "ann_ret_ci_95": _ci(rets),
        "max_dd_ci_95": _ci(mdds),
        "ir_ci_95": _ci(irs),
    }

def run_net_of_cost_backtest(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    cost_bps: float = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Institutional net-of-cost backtest computing Annual Return, Volatility, Sharpe, Sortino,
    Calmar, Max Drawdown, Ulcer Index, Tracking Error, Information Ratio, Hit Ratio,
    95% Conditional VaR (CVaR), Upside/Downside Capture Ratios, Average Holding Period,
    and 95% Block-Bootstrap Confidence Intervals.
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
        var_95 = float(np.quantile(r, 0.05))
        tail = r[r <= var_95]
        cvar_95 = float(abs(tail.mean()) * 100.0) if not tail.empty else float(abs(var_95) * 100.0)
        return {
            "ann_return_pct": round(ann_ret * 100.0, 2),
            "ann_vol_pct": round(ann_vol * 100.0, 2),
            "sharpe": round(sharpe, 2),
            "sortino": round(sortino, 2),
            "calmar": round(calmar, 2),
            "max_dd_pct": round(max_dd * 100.0, 2),
            "ulcer_index": round(ulcer_idx, 2),
            "hit_ratio_pct": round(hit_ratio, 1),
            "cvar_95_daily_pct": round(cvar_95, 2),
        }

    tracking_err = float(active_ret.std(ddof=1) * np.sqrt(252))
    ann_active = float(active_ret.mean() * 252)
    info_ratio = (ann_active / tracking_err) if tracking_err > 1e-8 else 0.0

    up_days = bench_ret > 0
    dn_days = bench_ret < 0
    up_capture = float((net_ret[up_days].mean() / bench_ret[up_days].mean()) * 100.0) if up_days.any() and abs(bench_ret[up_days].mean()) > 1e-8 else 100.0
    dn_capture = float((net_ret[dn_days].mean() / bench_ret[dn_days].mean()) * 100.0) if dn_days.any() and abs(bench_ret[dn_days].mean()) > 1e-8 else 100.0
    avg_turn = float(turnover.mean())
    avg_hold_days = round(min(252.0, 1.0 / max(avg_turn, 1e-3)), 1)

    strat_m = _metrics(net_ret, eq_strat)
    strat_m["tracking_error_pct"] = round(tracking_err * 100.0, 2)
    strat_m["information_ratio"] = round(info_ratio, 2)
    strat_m["upside_capture_pct"] = round(up_capture, 1)
    strat_m["downside_capture_pct"] = round(dn_capture, 1)
    strat_m["avg_holding_days"] = avg_hold_days
    strat_m.update(_bootstrap_metric_ci(net_ret, bench_ret))

    summary = {
        "strategy": strat_m,
        "benchmark_60_40": _metrics(bench_ret, eq_bench),
        "avg_daily_turnover_pct": round(avg_turn * 100.0, 2),
    }
    curve = pd.DataFrame({
        "Strategy_Equity": eq_strat,
        "Benchmark_60_40": eq_bench,
        "Net_Return": net_ret,
        "Rolling_Vol_21d": net_ret.rolling(21, min_periods=5).std(ddof=1) * np.sqrt(252) * 100.0,
    }, index=common)
    return curve, summary
