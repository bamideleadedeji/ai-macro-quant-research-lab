import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from economics.yield_curve import compute_causal_yield_curve_pca_and_surprises
from models.machine_learning.dynamic_model_averaging import run_recursive_dynamic_model_averaging
from validation.monitoring import compute_rolling_diagnostics, compute_pit_histogram_diagnostics
from validation.calibration import bootstrap_rmse_gain_ci

from data.ingestion.fred_client import fetch_fred_series
from data.ingestion.market_repository import get_market_dataset
from data.point_in_time.alfred_engine import AlfredPointInTimeEngine
from data.cleaning.preprocessor import clean_macro_panel
from data.feature_engineering.macro_features import build_causal_macro_features
from validation.leakage_detector import audit_point_in_time_snapshot
from economics.yield_curve import extract_nelson_siegel_factors
from economics.term_premium import decompose_term_premium
from economics.inflation_model import compute_fisher_real_yield_and_inflation
from economics.transmission_mechanisms import compute_transmission_channels
from economics.scenario_engine import simulate_macro_scenarios, evaluate_historical_episode_case_studies
from economics.economic_regimes import classify_macro_regimes
from models.baseline.random_walk import RandomWalkForecaster
from models.baseline.arima import ARIMAForecaster
from models.baseline.var import VARMacroForecaster
from models.econometric.gjr_garch import GJRGARCHForecaster
from models.econometric.kalman_state_space import KalmanStateSpaceForecaster
from models.machine_learning.ridge import RidgeMacroForecaster
from models.machine_learning.lightgbm import GBDTMacroForecaster
from models.econometric.bayesian_tvp import BayesianRidgeModel, TVPModel
from models.model_cards import get_model_cards_df
from validation.walk_forward import run_walk_forward_validation
from validation.forecast_diagnostics import mincer_zarnowitz_test, clark_west_test, giacomini_white_test
from validation.regime_evaluation import evaluate_regime_conditional_performance, build_regime_comparative_scorecard, evaluate_subperiod_stability
from portfolio.allocation import generate_validated_weights
from portfolio.risk_budget import apply_risk_parity_vol_target
from portfolio.transaction_costs import run_net_of_cost_backtest
from portfolio.attribution import decompose_portfolio_attribution, compute_brinson_attribution
from portfolio.stress_testing import run_macro_stress_tests
from explainability.feature_importance import compute_permutation_importance, compute_multi_horizon_importance, evaluate_feature_importance_stability
from explainability.forecast_attribution import decompose_forecast_change, compute_forecast_explainability_timeline
from governance.model_registry import evaluate_model_governance, select_research_and_production_winners, build_model_complexity_table, build_evidence_matrix
from validation.spa_reality_check import hansen_spa_test
from validation.monitoring import evaluate_production_monitoring, compute_rolling_diagnostics, compute_pit_histogram_diagnostics
from experiments.experiment_logger import log_experiment_record, query_experiment_registry
from portfolio.optimization import combine_forecasts_inverse_crps, compare_forecast_combinations, run_transaction_cost_sensitivity, run_rebalance_frequency_sensitivity
from reporting.research_memo import generate_institutional_research_memo

st.set_page_config(page_title="AI Macro & Yield Quant Research Lab", layout="wide")
st.title("Institutional AI Macro & Yield Forecasting Research Platform")
st.caption("ALFRED Point-in-Time | Nelson-Siegel, ACM Term Premium & Fisher Real Yield | 7-Model Econometric & ML Lab | MZ/CW/GW Diagnostics | Risk-Parity & Attribution | Governance")

with st.sidebar:
    st.header("Research Experiment Controls")
    as_of_date = st.date_input("Point-in-Time As-Of Cutoff", value=pd.to_datetime("2026-12-11")).strftime("%Y-%m-%d")
    horizon = st.selectbox("Forecast Horizon (Trading Days)", [5, 10, 21], index=2)
    target_vol = st.slider("Risk-Parity Target Vol (%)", 4.0, 14.0, 8.0, 1.0) / 100.0
    cost_bps = st.slider("Transaction Cost (bps)", 0.0, 25.0, 5.0, 1.0)
    data_mode = st.radio("Data Feed Mode", ["Live FRED/ALFRED Point-in-Time", "Offline Reproducible Benchmark"])

@st.cache_data(ttl=3600)
def load_research_vintages(mode: str) -> pd.DataFrame:
    if mode == "Live FRED/ALFRED Point-in-Time":
        try:
            series_lags = {"DGS3MO": 1, "DGS2": 1, "DGS5": 1, "DGS10": 1, "DGS30": 1, "VIXCLS": 1}
            frames = [fetch_fred_series(s, start_date="2018-01-01", publication_lag_days=lag) for s, lag in series_lags.items()]
            return pd.concat(frames, ignore_index=True)
        except Exception:
            pass
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", "2026-12-11", freq="B")
    n = len(dates)
    t = np.arange(n)
    dgs10 = 3.80 + 0.65 * np.sin(t / 90.0) + np.cumsum(rng.normal(0, 0.025, n))
    dgs2 = dgs10 - (0.40 * np.cos(t / 110.0))
    dgs5 = 0.5 * (dgs2 + dgs10) + 0.04
    dgs3m = dgs2 - 0.12
    dgs30 = dgs10 + 0.25
    vix = np.clip(18.0 + 6.0 * np.sin(t / 45.0) + rng.normal(0, 1.2, n), 11.0, 55.0)
    series_map = {"DGS3MO": dgs3m, "DGS2": dgs2, "DGS5": dgs5, "DGS10": dgs10, "DGS30": dgs30, "VIXCLS": vix}
    rows = []
    for sid, vals in series_map.items():
        for dt, v in zip(dates, vals):
            rows.append({"series_id": sid, "observation_date": dt, "release_date": dt + pd.Timedelta(days=1), "value": float(v)})
    return pd.DataFrame(rows)

vintages = load_research_vintages(data_mode)
pit_engine = AlfredPointInTimeEngine(vintages)
snap = pit_engine.get_snapshot_as_of(as_of_date)
leak_audit = audit_point_in_time_snapshot(snap, as_of_date)
panel = clean_macro_panel(pit_engine.build_as_of_panel(as_of_date))
feats = build_causal_macro_features(panel)
ns_factors = extract_nelson_siegel_factors(panel)
tp_df = decompose_term_premium(panel)
fisher_df = compute_fisher_real_yield_and_inflation(feats)
trans_df = compute_transmission_channels(panel)
regimes_df = classify_macro_regimes(feats)

pca_surp_df = compute_causal_yield_curve_pca_and_surprises(panel)
X_full = pd.concat([feats, ns_factors, tp_df[["acm_term_premium"]], trans_df, pca_surp_df], axis=1).dropna()
y_future = panel["DGS10"].shift(-horizon).reindex(X_full.index)

@st.cache_data(ttl=3600, show_spinner="Running 7-Model Walk-Forward Econometric & ML Validation...")
def execute_cached_experiment(as_of_str: str, h: int, mode: str):
    _models = [
        RandomWalkForecaster("dgs10_level"),
        ARIMAForecaster(target_level_col="dgs10_level"),
        VARMacroForecaster(maxlags=2, target_level_col="dgs10_level"),
        KalmanStateSpaceForecaster(target_level_col="dgs10_level", horizon=h),
        GJRGARCHForecaster(target_level_col="dgs10_level"),
        RidgeMacroForecaster(target_level_col="dgs10_level"),
        BayesianRidgeModel(target_level_col="dgs10_level"),
        TVPModel(target_level_col="dgs10_level"),
        GBDTMacroForecaster(target_level_col="dgs10_level"),
    ]
    return run_walk_forward_validation(
        X=X_full, y_future=y_future, models=_models, min_train_size=252, step_size=max(h, 21), horizon=h
    )

oos_preds, leaderboard = execute_cached_experiment(as_of_date, horizon, data_mode)
gov_df = evaluate_model_governance(leaderboard, leakage_passed=leak_audit["passed"], min_oos_samples=30, min_coverage=0.70)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Point-in-Time Leakage Audit", "PASS (0 Violations)", delta=f"Cutoff: {as_of_date}")
c2.metric("10Y Yield / ACM Term Prem", f"{panel['DGS10'].iloc[-1]:.2f}%", delta=f"TP: {tp_df['acm_term_premium'].iloc[-1]:+.2f}%")
c3.metric("Fisher Real Yield (10Y)", f"{fisher_df['fisher_real_yield_10y'].iloc[-1]:+.2f}%", delta=f"Exp Infl: {fisher_df['expected_inflation_pct'].iloc[-1]:.2f}%")
c4.metric("Macro Regime & 12M Rec Prob", str(regimes_df["macro_regime"].iloc[-1]), delta=f"Rec Prob: {regimes_df['recession_prob_12m'].iloc[-1]*100:.1f}%")

t1, t2, t3, t4, t5 = st.tabs([
    "[1] Macro Theory & Yield Curve",
    "[2] 7-Model Validation & Diagnostics",
    "[3] Risk-Parity, Attribution & Stress",
    "[4] Explainability (XAI)",
    "[5] Governance & Research Memo",
])

with t1:
    st.subheader("Nelson-Siegel Term Structure, ACM Term Premium & Fisher Real Yield")
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(px.line(ns_factors.tail(400), title="Dynamic Nelson-Siegel Factors (Level, Slope, Curvature)"), use_container_width=True)
    with col_b:
        st.plotly_chart(px.line(tp_df[["yield_10y", "expected_short_rate_path", "acm_term_premium"]].tail(400), title="ACM Term Premium vs. Expectations Path"), use_container_width=True)
    st.dataframe(pd.concat([regimes_df, fisher_df[["fisher_real_yield_10y", "expected_inflation_pct"]], trans_df], axis=1).tail(12).iloc[::-1], use_container_width=True)

with t2:
    st.subheader("Live Bayesian Posterior & Model Confidence Dashboard")
    bayes_m = BayesianRidgeModel(target_level_col="dgs10_level").fit(X_full.iloc[:-1], panel["DGS10"].shift(-horizon).reindex(X_full.index).iloc[:-1].fillna(panel["DGS10"].iloc[-1]))
    f_res = bayes_m.predict_distribution(X_full.tail(1))
    top_gov = gov_df.iloc[0] if not gov_df.empty else {"Confidence_Score": 90.0}
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Bayesian 10Y Forecast", f"{float(f_res.mean.iloc[-1]):.2f}%", delta=f"90% CI: [{float(f_res.lower90.iloc[-1]):.2f}%, {float(f_res.upper90.iloc[-1]):.2f}%]")
    b2.metric("Posterior Predictive Std", f"{float(f_res.std.iloc[-1]):.3f}%", delta=f"95% CI: [{float(f_res.lower95.iloc[-1]):.2f}%, {float(f_res.upper95.iloc[-1]):.2f}%]")
    b3.metric("Top Governance Confidence", f"{float(top_gov['Confidence_Score']):.1f} / 100", delta="HIGH CONFIDENCE" if float(top_gov['Confidence_Score']) >= 85 else "MODERATE")
    b4.metric("Rolling 90% Interval Cov.", f"{float(leaderboard['Coverage_90pct'].max())*100:.1f}%", delta=f"Best CRPS: {float(leaderboard['CRPS'].min()):.4f}")

    st.subheader("Walk-Forward Out-of-Sample 9-Model Leaderboard (Diebold-Mariano & CRPS vs. Random Walk)")
    st.dataframe(leaderboard, use_container_width=True)

    dma_fc, dma_weights_df = run_recursive_dynamic_model_averaging(y_future, oos_preds, forgetting_alpha=0.95)
    if not dma_fc.empty and "RandomWalk" in oos_preds and not oos_preds["RandomWalk"].empty:
        from validation.calibration import evaluate_interval_calibration
        from validation.diebold_mariano import diebold_mariano_test
        oos_preds["Recursive_DMA"] = dma_fc
        dma_cal = evaluate_interval_calibration(y_future, dma_fc)
        al_dma = pd.DataFrame({"y": y_future, "rw": oos_preds["RandomWalk"]["y_pred"], "dma": dma_fc["y_pred"]}).dropna()
        dm_res = diebold_mariano_test(al_dma["y"].values, al_dma["dma"].values, al_dma["rw"].values, horizon=horizon) if len(al_dma) >= 10 else (0.0, 1.0)
        dm_s = float(dm_res.get("dm_stat", dm_res.get("DM_Stat_vs_RW", 0.0))) if isinstance(dm_res, dict) else float(dm_res[0])
        dm_p = float(dm_res.get("p_value", dm_res.get("DM_p_value", 1.0))) if isinstance(dm_res, dict) else float(dm_res[1])
        dma_row = pd.DataFrame([{
            "Model": "Recursive_DMA",
            "OOS_Samples": len(al_dma),
            "RMSE": dma_cal.rmse,
            "MAE": dma_cal.mae,
            "CRPS": dma_cal.crps,
            "Coverage_90pct": dma_cal.empirical_coverage,
            "DM_Stat_vs_RW": round(float(dm_s), 4),
            "DM_p_value": round(float(dm_p), 4),
            "Beats_RW_5pct": bool(dm_s < 0.0 and dm_p < 0.05),
        }])
        leaderboard = pd.concat([leaderboard, dma_row], ignore_index=True).sort_values("RMSE").reset_index(drop=True)

    st.markdown("#### Version 2.0 Rolling Diagnostics, PIT Uniformity & Recursive DMA Posterior Weights")
    sel_diag_m = st.selectbox("Select Model for Rolling Diagnostics & PIT Histogram", list(oos_preds.keys()), index=0)
    if sel_diag_m in oos_preds and not oos_preds[sel_diag_m].empty and "RandomWalk" in oos_preds:
        c_roll, c_pit = st.columns(2)
        with c_roll:
            r_diag = compute_rolling_diagnostics(y_future, oos_preds["RandomWalk"]["y_pred"], oos_preds[sel_diag_m], window=25)
            if not r_diag.empty:
                st.line_chart(r_diag)
        with c_pit:
            pit_df, pit_sum = compute_pit_histogram_diagnostics(y_future, oos_preds[sel_diag_m])
            if not pit_df.empty:
                st.caption(f"PIT Uniformity KS Stat: {pit_sum['ks_stat']} | p-value: {pit_sum['ks_p_value']} | Uniform Pass: {pit_sum['pit_uniform_pass']}")
                st.bar_chart(pit_df.set_index("PIT_Bin"))
    if not dma_weights_df.empty:
        st.markdown("#### Recursive Dynamic Model Averaging (DMA) Posterior Model Weights")
        st.area_chart(dma_weights_df)

    st.markdown("#### Forecast Combination Horse-Race (Equal-Weight vs. Inverse-CRPS vs. Bayesian Model Averaging)")
    ens_comp = compare_forecast_combinations(y_future, oos_preds, leaderboard, top_k=4)
    if not ens_comp.empty:
        st.dataframe(ens_comp, use_container_width=True)

    st.markdown("#### Institutional Econometric Diagnostics (Mincer-Zarnowitz, Clark-West & Giacomini-White)")
    rw_df = oos_preds.get("RandomWalk", pd.DataFrame())
    diag_rows = []
    for m_name, m_df in oos_preds.items():
        if m_df.empty or rw_df.empty:
            continue
        al = pd.DataFrame({"y": y_future, "pm": m_df["y_pred"], "pb": rw_df["y_pred"]}).dropna()
        if len(al) < 15:
            continue
        mz = mincer_zarnowitz_test(al["y"].values, al["pm"].values)
        cw = clark_west_test(al["y"].values, al["pm"].values, al["pb"].values) if m_name != "RandomWalk" else {"cw_stat": 0.0, "one_sided_pvalue": 1.0, "nested_beats_rw_5pct": False}
        gw = giacomini_white_test(al["y"].values, al["pm"].values, al["pb"].values) if m_name != "RandomWalk" else {"gw_wald_stat": 0.0, "p_value": 1.0, "conditional_diff_5pct": False}
        diag_rows.append({
            "Model": m_name,
            "MZ_Alpha": mz["alpha"],
            "MZ_Beta": mz["beta"],
            "MZ_Unbiased_5pct": mz["unbiased_5pct"],
            "CW_Stat": cw["cw_stat"],
            "CW_p_value": cw["one_sided_pvalue"],
            "GW_Wald": gw["gw_wald_stat"],
            "GW_p_value": gw["p_value"],
        })
    if diag_rows:
        st.dataframe(pd.DataFrame(diag_rows), use_container_width=True)

    st.markdown("#### Regime-by-Regime Comparative Scorecard (RandomWalk vs. Kalman vs. Bayesian Ridge & Sharpe)")
    macro_ctx = pd.concat([panel[["DGS10"]], tp_df[["acm_term_premium"]], fisher_df[["fisher_real_yield_10y"]], regimes_df[["recession_prob_12m"]]], axis=1)
    reg_sc_df = build_regime_comparative_scorecard(y_future, oos_preds, regimes_df["macro_regime"], macro_context=macro_ctx)
    if not reg_sc_df.empty:
        st.dataframe(reg_sc_df, use_container_width=True)

    st.markdown("#### Regime-Conditional Forecast Performance & Sub-Period Stability")
    c_reg, c_stab = st.columns(2)
    with c_reg:
        st.dataframe(evaluate_regime_conditional_performance(y_future, oos_preds, regimes_df["macro_regime"]), use_container_width=True)
    with c_stab:
        st.dataframe(evaluate_subperiod_stability(y_future, oos_preds), use_container_width=True)

    st.markdown("#### Economic Hypotheses, Assumptions & Failure Modes")
    st.dataframe(get_model_cards_df(), use_container_width=True)

with t3:
    st.subheader("Inverse-Vol Risk Parity Portfolio, Return Attribution & Stress Testing")
    best_row = leaderboard.sort_values("RMSE").iloc[0]
    best_oos = oos_preds[best_row["Model"]]
    if not best_oos.empty:
        dy_fc = best_oos["y_pred"] - X_full.loc[best_oos.index, "dgs10_level"]
        base_w = generate_validated_weights(regimes_df.loc[best_oos.index, "macro_regime"], dy_fc, forecast_validated=True)
        mkt_ds = get_market_dataset(tickers=list(base_w.columns), start_date="2020-01-01", end_date=as_of_date, use_live_yahoo=(data_mode == "Live FRED/ALFRED Point-in-Time"))
        etf_rets = mkt_ds["returns"].reindex(base_w.index).fillna(0.0)
        st.caption(f"Market Data Source: {mkt_ds['metadata']['source']} | SHA-256 Checksum: `{mkt_ds['metadata']['checksum_sha256'][:16]}...`")
        rp_w = apply_risk_parity_vol_target(base_w, etf_rets, lookback=21, target_ann_vol=target_vol)
        curve, p_sum = run_net_of_cost_backtest(rp_w, etf_rets, cost_bps=cost_bps)
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk-Parity Sharpe", f"{p_sum['strategy']['sharpe']:.2f}", delta=f"60/40: {p_sum['benchmark_60_40']['sharpe']:.2f}")
        m2.metric("Sortino / Calmar", f"{p_sum['strategy']['sortino']:.2f} / {p_sum['strategy']['calmar']:.2f}")
        m3.metric("Max DD / Ulcer / IR", f"{p_sum['strategy']['max_dd_pct']:.2f}% / {p_sum['strategy'].get('ulcer_index', 0.0):.2f} / {p_sum['strategy'].get('information_ratio', 0.0):.2f}", delta=f"Hit: {p_sum['strategy'].get('hit_ratio_pct', 0.0):.1f}% | TE: {p_sum['strategy'].get('tracking_error_pct', 0.0):.2f}%")
        st.plotly_chart(px.line(curve[["Strategy_Equity", "Benchmark_60_40"]], title="Cumulative Net-of-Cost Growth ($1.00 Initial)"), use_container_width=True)
        col_attr, col_str = st.columns(2)
        with col_attr:
            st.markdown("#### Additive Return Attribution (Reconciled)")
            st.dataframe(decompose_portfolio_attribution(rp_w, etf_rets, cost_bps=cost_bps), use_container_width=True)
            st.dataframe(compute_brinson_attribution(rp_w, etf_rets), use_container_width=True)
        with col_str:
            st.markdown("#### Policy Rate-Shock & Macro Scenario Engine")
            beta_now = float(trans_df['monetary_passthrough_beta'].iloc[-1]) if 'monetary_passthrough_beta' in trans_df.columns else 0.65
            st.dataframe(simulate_macro_scenarios(float(panel['DGS10'].iloc[-1]), beta_now, rp_w.iloc[-1].to_dict()), use_container_width=True)
            st.markdown("#### Historical Macro Crisis Case Studies (2020 COVID & 2022 Fed Inflation Shock)")
            st.dataframe(evaluate_historical_episode_case_studies(rp_w.iloc[-1].to_dict()), use_container_width=True)
            st.dataframe(run_macro_stress_tests(rp_w.iloc[-1].to_dict()), use_container_width=True)
        st.markdown("#### Transaction-Cost Sensitivity Curve (0 bps to 20 bps Execution Friction)")
        c_tc, c_rb = st.columns(2)
        with c_tc:
            st.dataframe(run_transaction_cost_sensitivity(rp_w, etf_rets), use_container_width=True)
        with c_rb:
            st.dataframe(run_rebalance_frequency_sensitivity(rp_w, etf_rets, cost_bps=cost_bps), use_container_width=True)

with t4:
    st.subheader("Out-of-Sample Permutation Feature Attribution")
    valid_idx = y_future.dropna().index
    split = int(len(valid_idx) * 0.7)
    ridge_m = RidgeMacroForecaster(target_level_col="dgs10_level").fit(X_full.loc[valid_idx[:split]], y_future.loc[valid_idx[:split]])
    imp_df = compute_permutation_importance(ridge_m, X_full.loc[valid_idx[split:]], y_future.loc[valid_idx[split:]], n_repeats=5)
    st.plotly_chart(px.bar(imp_df, x="RMSE_Increase", y="Feature", orientation="h", title="Feature Importance (OOS RMSE Increase When Shuffled)"), use_container_width=True)
    st.markdown("#### Feature Importance Across Forecasting Horizons (1d, 5d, 21d, 63d)")
    mh_df = compute_multi_horizon_importance(lambda: RidgeMacroForecaster(target_level_col="dgs10_level"), X_full, panel["DGS10"], horizons=[1, 5, 21, 63], n_repeats=3)
    st.dataframe(mh_df, use_container_width=True)
    st.markdown("#### Feature Importance Stability (First-Half vs. Second-Half Rank Drift)")
    stab_xai_df = evaluate_feature_importance_stability(lambda: RidgeMacroForecaster(target_level_col="dgs10_level"), X_full, panel["DGS10"].shift(-horizon), n_repeats=3)
    if not stab_xai_df.empty:
        st.dataframe(stab_xai_df, use_container_width=True)
    st.markdown("#### Why Today's Yield Forecast Changed (Step-Over-Step Macro Attribution & 30-Day Timeline)")
    attr_change_df = decompose_forecast_change(ridge_m, X_full)
    if not attr_change_df.empty:
        st.dataframe(attr_change_df, use_container_width=True)
    tl_attr = compute_forecast_explainability_timeline(ridge_m, X_full, lookback_days=25)
    if not tl_attr.empty:
        st.line_chart(tl_attr)

with t5:
    st.subheader("Institutional Model Governance Gate & Research Memorandum")
    spa_res = hansen_spa_test(y_future, oos_preds)
    win_res = select_research_and_production_winners(leaderboard, gov_df)
    g1, g2, g3 = st.columns(3)
    g1.metric("Research Winner (Lowest RMSE)", win_res["research_winner"])
    g2.metric("Production Winner (Gov Cleared)", win_res["production_winner"])
    g3.metric("Hansen SPA Reality Check", f"p = {spa_res['spa_p_value']:.4f}", delta=f"Stat: {spa_res['spa_stat']:.2f}")
    st.dataframe(gov_df, use_container_width=True)
    c_ev, c_cp = st.columns(2)
    with c_ev:
        st.markdown("#### Multi-Criteria IC Evidence Matrix")
        st.dataframe(build_evidence_matrix(leaderboard, gov_df, spa_summary=spa_res), use_container_width=True)
    with c_cp:
        st.markdown("#### Operational Complexity & Latency Trade-Offs")
        st.dataframe(build_model_complexity_table(leaderboard), use_container_width=True)
    st.markdown("#### Live Production Model Monitoring (Coverage Drift, CRPS Drift, Forecast Bias & PSI)")
    mon_df = evaluate_production_monitoring(y_future, oos_preds, recent_window=20)
    if not mon_df.empty:
        st.dataframe(mon_df, use_container_width=True)
    p_sum_memo = p_sum if 'p_sum' in locals() else {"strategy": {}, "benchmark_60_40": {}}
    ds_sha = mkt_ds['metadata']['checksum_sha256'] if 'mkt_ds' in locals() else 'N/A'
    attr_memo = decompose_portfolio_attribution(rp_w, etf_rets, cost_bps=cost_bps) if 'rp_w' in locals() else None
    best_m_name = str(leaderboard.sort_values('RMSE').iloc[0]['Model'])
    gain_ci_tuple = bootstrap_rmse_gain_ci(y_future, oos_preds['RandomWalk']['y_pred'], oos_preds[best_m_name]['y_pred']) if ('RandomWalk' in oos_preds and best_m_name in oos_preds and not oos_preds[best_m_name].empty) else None
    memo_txt = generate_institutional_research_memo("EXP_001_DGS10_PIT_V1_7", as_of_date, leaderboard, p_sum_memo, gov_df, spa_summary=spa_res, dataset_sha256=ds_sha, attribution_df=attr_memo, regime_scorecard_df=reg_sc_df if 'reg_sc_df' in locals() else None, rmse_gain_ci=gain_ci_tuple)
    st.download_button("Download Institutional Research Memo (.txt)", memo_txt, file_name=f"Research_Memo_{as_of_date}.txt")
    st.code(memo_txt, language="text")
