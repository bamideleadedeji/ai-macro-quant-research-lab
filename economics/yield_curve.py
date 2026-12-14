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

def compute_causal_yield_curve_pca_and_surprises(
    panel: pd.DataFrame,
    min_window: int = 60,
) -> pd.DataFrame:
    """
    Compute strictly causal expanding-window Yield-Curve Principal Components (PC1 Level,
    PC2 Slope, PC3 Curvature) and a standardized Macro/Rate Surprise Index.
    At each date t, PCA eigenvectors are estimated exclusively from observations <= t.
    """
    tenor_cols = [c for c in ["DGS3MO", "DGS2", "DGS5", "DGS10", "DGS30"] if c in panel.columns]
    out = pd.DataFrame(index=panel.index)
    if len(tenor_cols) < 3:
        out["yc_pc1_level"] = 0.0
        out["yc_pc2_slope"] = 0.0
        out["yc_pc3_curvature"] = 0.0
        out["macro_surprise_index"] = 0.0
        return out

    Y = panel[tenor_cols].ffill().bfill()
    n = len(Y)
    pc1 = np.zeros(n)
    pc2 = np.zeros(n)
    pc3 = np.zeros(n)

    vals = Y.values
    for t in range(n):
        start_end = max(t + 1, min(min_window, n))
        hist = vals[:start_end]
        mu = hist.mean(axis=0)
        centered = hist - mu
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        # Anchor sign convention: PC1 positive with 10Y, PC2 positive with 10Y-2Y slope
        if vt[0, -1] < 0:
            vt[0] *= -1.0
        if vt.shape[0] > 1 and (vt[1, -1] - vt[1, 0]) < 0:
            vt[1] *= -1.0
        x_t = vals[t] - mu
        scores = x_t @ vt[:3].T
        pc1[t] = scores[0]
        pc2[t] = scores[1] if len(scores) > 1 else 0.0
        pc3[t] = scores[2] if len(scores) > 2 else 0.0

    out["yc_pc1_level"] = pc1
    out["yc_pc2_slope"] = pc2
    out["yc_pc3_curvature"] = pc3

    # Macro & Rate Surprise Index: z-scored 5-day yield & volatility innovations
    dy10_5d = panel["DGS10"].diff(5).fillna(0.0) if "DGS10" in panel.columns else pd.Series(0.0, index=panel.index)
    dvix_5d = panel["VIXCLS"].diff(5).fillna(0.0) if "VIXCLS" in panel.columns else pd.Series(0.0, index=panel.index)
    z_y = dy10_5d / dy10_5d.expanding(min_periods=20).std().replace(0.0, np.nan).fillna(0.15)
    z_v = dvix_5d / dvix_5d.expanding(min_periods=20).std().replace(0.0, np.nan).fillna(2.50)
    out["macro_surprise_index"] = (0.65 * z_y + 0.35 * z_v).clip(-4.0, 4.0).fillna(0.0)
    return out

