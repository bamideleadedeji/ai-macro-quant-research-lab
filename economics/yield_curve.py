import numpy as np
import pandas as pd

def nelson_siegel_loadings(maturities_years: np.ndarray, decay_lambda: float = 0.0609) -> np.ndarray:
    """
    Computes classic Diebold-Li / Nelson-Siegel factor loadings [Level, Slope, Curvature]
    for given maturities in years (lambda=0.0609 maximizes curvature loading at 30 months).
    """
    tau = np.asarray(maturities_years, dtype=float)
    lam_tau = np.maximum(decay_lambda * tau, 1e-8)
    level = np.ones_like(tau)
    slope = (1.0 - np.exp(-lam_tau)) / lam_tau
    curvature = slope - np.exp(-lam_tau)
    return np.column_stack([level, slope, curvature])

def extract_nelson_siegel_factors(
    yield_panel: pd.DataFrame,
    maturity_map: dict[str, float] | None = None,
    decay_lambda: float = 0.0609,
) -> pd.DataFrame:
    """
    Fits cross-sectional OLS on each date `t` to extract causal Level (Beta0), Slope (Beta1),
    and Curvature (Beta2) factors from available Treasury maturities.
    """
    default_map = {
        "DGS3MO": 0.25,
        "DGS6MO": 0.50,
        "DGS1": 1.0,
        "DGS2": 2.0,
        "DGS5": 5.0,
        "DGS10": 10.0,
        "DGS30": 30.0,
    }
    m_map = maturity_map or default_map
    cols = [c for c in m_map.keys() if c in yield_panel.columns]
    if len(cols) < 3:
        raise ValueError(f"Need at least 3 yield maturities for Nelson-Siegel decomposition; found {cols}")

    taus = np.array([m_map[c] for c in cols], dtype=float)
    X = nelson_siegel_loadings(taus, decay_lambda=decay_lambda)
    pinv_X = np.linalg.pinv(X)

    records = []
    for dt, row in yield_panel[cols].iterrows():
        y = row.values.astype(float)
        if np.isnan(y).any():
            records.append({"as_of_date": dt, "ns_level": np.nan, "ns_slope": np.nan, "ns_curvature": np.nan})
            continue
        betas = pinv_X @ y
        records.append({
            "as_of_date": dt,
            "ns_level": float(betas[0]),
            "ns_slope": float(betas[1]),
            "ns_curvature": float(betas[2]),
        })
    out = pd.DataFrame(records).set_index("as_of_date")
    return out
