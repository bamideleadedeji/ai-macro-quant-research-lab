"""
Bayesian Module: Recursive Dynamic Model Averaging (DMA)
========================================================
Implements Raftery, Karny & Ettler (2010) adaptive Bayesian model combination with
exponential forgetting factor alpha in (0, 1]:
  - Prediction step : pi_{t|t-1, k} = (pi_{t-1|t-1, k}^alpha + eps) / sum_j (...)
  - Update step     : pi_{t|t, k}   propto pi_{t|t-1, k} * f_k(y_t | y_{1:t-1})
  - Mixture density : mu_DMA = sum_k pi_{t|t-1, k} * mu_{t, k}
                      var_DMA = sum_k pi_{t|t-1, k} * (sigma_{t, k}^2 + (mu_{t, k} - mu_DMA)^2)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

def run_recursive_dynamic_model_averaging(
    y_true: pd.Series,
    oos_preds: dict[str, pd.DataFrame],
    forgetting_alpha: float = 0.95,
    nominal_coverage: float = 0.90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run causal recursive Dynamic Model Averaging (DMA) across out-of-sample challengers.
    Returns (dma_forecast_df, posterior_weights_df).
    """
    valid_models = [m for m, df in oos_preds.items() if not df.empty and {"y_pred", "lower", "upper"}.issubset(df.columns)]
    if len(valid_models) < 2:
        return pd.DataFrame(), pd.DataFrame()

    ref_idx = oos_preds[valid_models[0]].index.intersection(y_true.dropna().index)
    if len(ref_idx) < 5:
        return pd.DataFrame(), pd.DataFrame()

    z = float(norm.ppf(1.0 - (1.0 - nominal_coverage) / 2.0))
    K = len(valid_models)
    pi_post = np.ones(K) / K
    alpha = float(np.clip(forgetting_alpha, 0.50, 1.0))

    mu_mat = np.zeros((len(ref_idx), K))
    sig_mat = np.zeros((len(ref_idx), K))
    for j, m in enumerate(valid_models):
        al = oos_preds[m].reindex(ref_idx).ffill().bfill()
        mu_mat[:, j] = al["y_pred"].values
        sig_mat[:, j] = np.maximum((al["upper"].values - al["lower"].values) / (2.0 * z), 1e-4)

    y_vec = y_true.reindex(ref_idx).values
    dma_mu = np.zeros(len(ref_idx))
    dma_lo = np.zeros(len(ref_idx))
    dma_hi = np.zeros(len(ref_idx))
    weight_hist = np.zeros((len(ref_idx), K))

    for t in range(len(ref_idx)):
        pi_prior = (pi_post ** alpha) + 1e-6
        pi_prior /= np.sum(pi_prior)
        weight_hist[t] = pi_prior

        m_t = float(np.sum(pi_prior * mu_mat[t]))
        v_t = float(np.sum(pi_prior * (sig_mat[t] ** 2 + (mu_mat[t] - m_t) ** 2)))
        s_t = max(np.sqrt(v_t), 1e-4)
        dma_mu[t] = m_t
        dma_lo[t] = m_t - z * s_t
        dma_hi[t] = m_t + z * s_t

        liks = norm.pdf(y_vec[t], loc=mu_mat[t], scale=sig_mat[t]) + 1e-12
        pi_post = pi_prior * liks
        pi_post /= np.sum(pi_post)

    fc_df = pd.DataFrame({"y_pred": dma_mu, "lower": dma_lo, "upper": dma_hi}, index=ref_idx)
    w_df = pd.DataFrame(weight_hist, index=ref_idx, columns=valid_models).round(4)
    return fc_df, w_df
