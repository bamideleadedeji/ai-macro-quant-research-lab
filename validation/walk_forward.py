import copy
import numpy as np
import pandas as pd
from models.base_forecaster import BaseForecaster
from validation.diebold_mariano import diebold_mariano_test
from validation.calibration import evaluate_interval_calibration, apply_conformal_recalibration

def run_walk_forward_validation(
    X: pd.DataFrame,
    y_future: pd.Series,
    models: list[BaseForecaster],
    benchmark_name: str = "RandomWalk",
    min_train_size: int = 80,
    step_size: int = 10,
    horizon: int = 5,
    alpha: float = 0.10,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Strict expanding-window walk-forward out-of-sample evaluation:
    At origin index `t`, training uses ONLY indices `<= t - horizon` so target labels `y_{t+h}`
    never overlap with the out-of-sample test point `t`.
    """
    common = X.index.intersection(y_future.dropna().index)
    X_all = X.loc[common]
    y_all = y_future.loc[common]
    n = len(X_all)

    oos_records: dict[str, list[pd.DataFrame]] = {m.name: [] for m in models}
    for origin in range(min_train_size, n, step_size):
        train_end = origin - horizon
        if train_end < 30:
            continue
        X_train = X_all.iloc[:train_end]
        y_train = y_all.iloc[:train_end]
        X_test = X_all.iloc[origin : min(origin + step_size, n)]
        if X_test.empty:
            continue

        for m in models:
            inst = copy.deepcopy(m)
            inst.fit(X_train, y_train)
            preds = inst.predict_with_intervals(X_test, alpha=alpha)
            oos_records[m.name].append(preds)

    oos_preds = {name: (pd.concat(chunks) if chunks else pd.DataFrame()) for name, chunks in oos_records.items()}
    bench_df = oos_preds.get(benchmark_name, pd.DataFrame())

    summary_rows = []
    for m in models:
        pdf = oos_preds[m.name]
        if not pdf.empty:
            pdf = apply_conformal_recalibration(y_all, pdf, alpha=alpha, min_calib=15)
            oos_preds[m.name] = pdf
        cal = evaluate_interval_calibration(y_all, pdf, nominal_coverage=1.0 - alpha)
        if m.name != benchmark_name and not bench_df.empty and not pdf.empty:
            aligned = pd.DataFrame({"y": y_all, "pm": pdf["y_pred"], "pb": bench_df["y_pred"]}).dropna()
            dm = diebold_mariano_test(aligned["y"].values, aligned["pm"].values, aligned["pb"].values, horizon=horizon)
        else:
            dm = {"dm_stat": 0.0, "p_value": 1.0, "beats_benchmark_5pct": False}

        summary_rows.append({
            "Model": m.name,
            "Family": m.family,
            "OOS_Samples": len(pdf),
            "RMSE": cal["rmse"],
            "MAE": cal["mae"],
            "Coverage_90pct": cal["empirical_coverage"],
            "Calib_Error": cal.get("calibration_error", 0.0),
            "CRPS": cal.get("crps", 0.0),
            "Interval_Width": cal["mean_width"],
            "DM_Stat_vs_RW": dm["dm_stat"],
            "DM_p_value": dm["p_value"],
            "Beats_RW_5pct": dm["beats_benchmark_5pct"],
        })

    return oos_preds, pd.DataFrame(summary_rows)
