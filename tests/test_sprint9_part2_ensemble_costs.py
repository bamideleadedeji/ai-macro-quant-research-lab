import numpy as np
import pandas as pd
from portfolio.optimization import combine_forecasts_inverse_crps, run_transaction_cost_sensitivity

def test_ensemble_and_cost_sensitivity():
    idx = pd.date_range("2025-01-01", periods=40, freq="B")
    p1 = pd.DataFrame({"y_pred": np.full(40, 4.10), "lower": np.full(40, 3.90), "upper": np.full(40, 4.30)}, index=idx)
    p2 = pd.DataFrame({"y_pred": np.full(40, 4.20), "lower": np.full(40, 4.00), "upper": np.full(40, 4.40)}, index=idx)
    lb = pd.DataFrame([{"Model": "M1", "CRPS": 0.05, "RMSE": 0.10}, {"Model": "M2", "CRPS": 0.10, "RMSE": 0.15}])
    ens = combine_forecasts_inverse_crps({"M1": p1, "M2": p2}, lb, top_k=2)
    assert np.allclose(ens["y_pred"], (2/3)*4.10 + (1/3)*4.20)

    cols = ["SPY", "TLT", "IEF", "SHY", "GLD"]
    w = pd.DataFrame([[0.40, 0.20, 0.15, 0.15, 0.10]] * 40, index=idx, columns=cols)
    rng = np.random.default_rng(14)
    rets = pd.DataFrame(rng.normal(0.0004, 0.007, size=(40, 5)), index=idx, columns=cols)
    sens = run_transaction_cost_sensitivity(w, rets, bps_grid=[0.0, 5.0, 20.0])
    assert len(sens) == 3
    assert sens.iloc[0]["Ann_Return_Pct"] >= sens.iloc[2]["Ann_Return_Pct"]
