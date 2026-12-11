import numpy as np
from scipy.stats import t as student_t

def diebold_mariano_test(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_benchmark: np.ndarray,
    horizon: int = 1,
    loss: str = "mse",
) -> dict:
    """
    Two-sided Diebold-Mariano (1995) test with Harvey-Leybourne-Newbold (1997)
    small-sample variance correction comparing model forecast accuracy against a benchmark.
    Negative DM statistic indicates the challenger model has lower forecast error than the benchmark.
    """
    yt = np.asarray(y_true, dtype=float)
    ym = np.asarray(y_pred_model, dtype=float)
    yb = np.asarray(y_pred_benchmark, dtype=float)
    mask = ~(np.isnan(yt) | np.isnan(ym) | np.isnan(yb))
    yt, ym, yb = yt[mask], ym[mask], yb[mask]
    n = len(yt)
    if n < 10:
        return {"dm_stat": 0.0, "p_value": 1.0, "n": n, "beats_benchmark_5pct": False}

    e_m = yt - ym
    e_b = yt - yb
    if loss == "mae":
        d = np.abs(e_m) - np.abs(e_b)
    else:
        d = (e_m ** 2) - (e_b ** 2)

    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    # Newey-West long-run variance up to lag h-1
    gamma_0 = float(np.dot(d_centered, d_centered) / n)
    var_d = gamma_0
    max_lag = max(0, int(horizon) - 1)
    for lag in range(1, min(max_lag + 1, n // 2)):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        var_d += 2.0 * weight * gamma_k

    if var_d <= 1e-16:
        return {"dm_stat": 0.0, "p_value": 1.0, "n": n, "beats_benchmark_5pct": False}

    dm_raw = d_mean / np.sqrt(var_d / n)
    # Harvey-Leybourne-Newbold correction
    h = max(1, int(horizon))
    hln_factor = np.sqrt(max(1e-8, (n + 1 - 2 * h + (h * (h - 1)) / n) / n))
    dm_stat = float(dm_raw * hln_factor)
    p_value = float(2.0 * (1.0 - student_t.cdf(abs(dm_stat), df=max(1, n - 1))))

    return {
        "dm_stat": round(dm_stat, 4),
        "p_value": round(p_value, 4),
        "n": n,
        "beats_benchmark_5pct": bool((dm_stat < 0.0) and (p_value < 0.05)),
    }
