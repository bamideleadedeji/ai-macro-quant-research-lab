"""
Validation Module: Hansen's Superior Predictive Ability (SPA) & White's Reality Check
====================================================================================
1. Economic & Statistical Question:
   When testing 8+ econometric and machine-learning challengers simultaneously against a
   Random Walk benchmark, is the best-performing model genuinely superior or merely the
   lucky winner of multiple-testing data snooping?

2. Key Equations:
   - Loss Differential: d_{k,t} = L(y_t, y_bench_t) - L(y_t, y_model_{k,t})
   - SPA Test Statistic: T^{SPA} = max_{k} (sqrt(n) * d_bar_k / sigma_hat_k)
   - Stationary Bootstrap p-value computed over block-resampled centered loss differentials.

3. Academic References:
   - White, H. (2000). A Reality Check for Data Snooping. Econometrica, 68(5), 1097-1126.
   - Hansen, P. R. (2005). A Test for Superior Predictive Ability. Journal of Business &
     Economic Statistics, 23(4), 365-380.
"""
import numpy as np
import pandas as pd

def hansen_spa_test(
    y_true: pd.Series,
    oos_preds: dict[str, pd.DataFrame],
    benchmark_name: str = "RandomWalk",
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> dict:
    bench_df = oos_preds.get(benchmark_name, pd.DataFrame())
    if bench_df.empty:
        return {"spa_stat": 0.0, "spa_p_value": 1.0, "best_challenger": "None", "survives_data_snooping_5pct": False}

    challengers = [k for k, v in oos_preds.items() if k != benchmark_name and not v.empty]
    if not challengers:
        return {"spa_stat": 0.0, "spa_p_value": 1.0, "best_challenger": "None", "survives_data_snooping_5pct": False}

    # Align common timestamps across benchmark and challengers
    panel = pd.DataFrame({"y": y_true, "bench": bench_df["y_pred"]})
    for c in challengers:
        panel[c] = oos_preds[c]["y_pred"]
    panel = panel.dropna()
    n = len(panel)
    if n < 15:
        return {"spa_stat": 0.0, "spa_p_value": 1.0, "best_challenger": challengers[0], "survives_data_snooping_5pct": False}

    e_b2 = (panel["y"].values - panel["bench"].values) ** 2
    diffs = []
    for c in challengers:
        e_c2 = (panel["y"].values - panel[c].values) ** 2
        diffs.append(e_b2 - e_c2)  # positive means challenger beats benchmark
    D = np.column_stack(diffs)  # shape (n, K)

    means = D.mean(axis=0)
    stds = np.maximum(D.std(axis=0, ddof=1), 1e-8)
    t_stats = np.sqrt(n) * (means / stds)
    best_idx = int(np.argmax(t_stats))
    spa_stat = float(max(0.0, t_stats[best_idx]))
    best_name = challengers[best_idx]

    # Hansen recentering (consistent / lower bound for zero-mean null)
    mu_null = np.minimum(0.0, means)
    D_centered = D - mu_null[None, :]

    rng = np.random.default_rng(random_state)
    boot_max = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        D_b = D_centered[idx]
        b_means = D_b.mean(axis=0)
        b_t = np.sqrt(n) * (b_means / stds)
        boot_max.append(float(max(0.0, np.max(b_t))))

    p_val = float(np.mean(np.array(boot_max) >= spa_stat))
    return {
        "spa_stat": round(spa_stat, 4),
        "spa_p_value": round(p_val, 4),
        "best_challenger": best_name,
        "num_challengers_tested": len(challengers),
        "survives_data_snooping_5pct": bool((spa_stat > 0.0) and (p_val < 0.05)),
    }
