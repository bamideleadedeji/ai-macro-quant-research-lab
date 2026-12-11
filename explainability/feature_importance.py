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
    """
    Model-agnostic out-of-sample permutation feature attribution measuring RMSE degradation
    when each macro/yield-curve predictor is shuffled.
    """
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
