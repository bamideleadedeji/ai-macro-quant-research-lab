import numpy as np
import pandas as pd
from models.base_forecaster import BaseForecaster

def compute_permutation_importance(
    fitted_model: BaseForecaster,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    base_pred = fitted_model.predict_with_intervals(X_val)["y_pred"]
    aligned = pd.DataFrame({"y": y_val, "p": base_pred}).dropna()
    base_rmse = float(np.sqrt(np.mean((aligned["y"] - aligned["p"]) ** 2)))

    rows = []
    for col in X_val.columns:
        deltas = []
        for _ in range(n_repeats):
            X_perm = X_val.copy()
            X_perm[col] = rng.permutation(X_perm[col].values)
            perm_pred = fitted_model.predict_with_intervals(X_perm)["y_pred"]
            al_p = pd.DataFrame({"y": y_val, "p": perm_pred}).dropna()
            perm_rmse = float(np.sqrt(np.mean((al_p["y"] - al_p["p"]) ** 2)))
            deltas.append(perm_rmse - base_rmse)
        rows.append({
            "Feature": col,
            "RMSE_Increase": round(float(np.mean(deltas)), 5),
            "Std_Error": round(float(np.std(deltas, ddof=1)), 5),
        })
    return pd.DataFrame(rows).sort_values("RMSE_Increase", ascending=False).reset_index(drop=True)

def compute_multi_horizon_importance(
    model_factory_fn,
    X_full: pd.DataFrame,
    target_series: pd.Series,
    horizons: list[int] = [1, 5, 21, 63],
    n_repeats: int = 5,
) -> pd.DataFrame:
    """
    Evaluates how macro vs. persistence feature importance shifts across short (1d/5d)
    versus medium/long (21d/63d) forecasting horizons.
    """
    frames = []
    for h in horizons:
        y_h = target_series.shift(-h).reindex(X_full.index).dropna()
        common = X_full.index.intersection(y_h.index)
        if len(common) < 60:
            continue
        split = int(len(common) * 0.7)
        m = model_factory_fn().fit(X_full.loc[common[:split]], y_h.loc[common[:split]])
        imp = compute_permutation_importance(m, X_full.loc[common[split:]], y_h.loc[common[split:]], n_repeats=n_repeats)
        imp["Horizon_Days"] = f"{h}d"
        frames.append(imp[["Feature", "Horizon_Days", "RMSE_Increase"]])
    if not frames:
        return pd.DataFrame(columns=["Feature", "Horizon_Days", "RMSE_Increase"])
    long_df = pd.concat(frames, ignore_index=True)
    return long_df.pivot(index="Feature", columns="Horizon_Days", values="RMSE_Increase").fillna(0.0).reset_index()

def evaluate_feature_importance_stability(
    model_factory,
    X: pd.DataFrame,
    y_future: pd.Series,
    n_repeats: int = 3,
) -> pd.DataFrame:
    """Measure First-Half vs. Second-Half feature importance rank stability and top persistent drivers."""
    valid = pd.DataFrame({"y": y_future}).join(X, how="inner").dropna()
    if len(valid) < 80:
        return pd.DataFrame()
    mid = len(valid) // 2
    s1 = valid.iloc[:mid]
    s2 = valid.iloc[mid:]
    sp1 = int(len(s1) * 0.7)
    sp2 = int(len(s2) * 0.7)

    m1 = model_factory().fit(s1[X.columns].iloc[:sp1], s1["y"].iloc[:sp1])
    m2 = model_factory().fit(s2[X.columns].iloc[:sp2], s2["y"].iloc[:sp2])
    imp1 = compute_permutation_importance(m1, s1[X.columns].iloc[sp1:], s1["y"].iloc[sp1:], n_repeats=n_repeats).set_index("Feature")["RMSE_Increase"]
    imp2 = compute_permutation_importance(m2, s2[X.columns].iloc[sp2:], s2["y"].iloc[sp2:], n_repeats=n_repeats).set_index("Feature")["RMSE_Increase"]

    comp = pd.DataFrame({"First_Half_Imp": imp1, "Second_Half_Imp": imp2}).fillna(0.0)
    comp["Mean_Importance"] = (comp["First_Half_Imp"] + comp["Second_Half_Imp"]) / 2.0
    comp["Importance_Drift"] = (comp["Second_Half_Imp"] - comp["First_Half_Imp"]).abs()
    return comp.sort_values("Mean_Importance", ascending=False).reset_index().round(5)

