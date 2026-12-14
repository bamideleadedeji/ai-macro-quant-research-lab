"""
Governance Module: Modular 7-Pillar Scoring, Decision Engine & Auditable Registry
===================================================================================
Separates governance responsibilities cleanly into:
  1. `GovernanceScorer`         -> Computes deterministic 0-100 pillar scores
  2. `GovernanceDecisionEngine` -> Applies promotion, lifecycle stage & retirement rules
  3. `GovernanceReporter`       -> Formats IC rationales and persists immutable JSON registries
"""
import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd

DEFAULT_GOVERNANCE_WEIGHTS = {
    "pit_integrity": 20.0,
    "calibration": 20.0,
    "accuracy": 15.0,
    "statistical_edge": 15.0,
    "stability": 10.0,
    "interpretability": 10.0,
    "portfolio_readiness": 10.0,
}

INTERPRETABLE_MODELS = {
    "RandomWalk", "ARIMA_111", "VAR_YieldCurve", "Kalman_StateSpace",
    "Ridge_Macro", "Bayesian_Ridge", "Bayesian_TVP",
}

class GovernanceScorer:
    """Computes auditable 7-pillar Governance Confidence Scores (0-100)."""

    def __init__(self, weights: dict[str, float] | None = None, nominal_coverage: float = 0.90):
        self.weights = weights or DEFAULT_GOVERNANCE_WEIGHTS
        self.nominal_coverage = float(nominal_coverage)

    def score_components(self, row: pd.Series, best_rmse: float, worst_rmse: float, leakage_passed: bool) -> tuple[float, float, float]:
        w = self.weights
        pit_pts = w["pit_integrity"] if leakage_passed else 0.0

        cov = float(row.get("Coverage_90pct", 0.0))
        cal_pts = w["calibration"] * max(0.0, 1.0 - (abs(cov - self.nominal_coverage) / 0.25))

        rmse = float(row.get("RMSE", worst_rmse))
        spread = max(worst_rmse - best_rmse, 1e-8)
        acc_pts = w["accuracy"] * np.clip(1.0 - ((rmse - best_rmse) / spread), 0.0, 1.0)

        m_name = str(row.get("Model", ""))
        dm_stat = float(row.get("DM_Stat_vs_RW", 0.0))
        dm_p = float(row.get("DM_p_value", 1.0))
        if m_name == "RandomWalk":
            sig_pts = w["statistical_edge"]
        elif dm_stat < 0.0:
            sig_pts = w["statistical_edge"] * max(0.0, 1.0 - dm_p)
        else:
            sig_pts = 0.2 * w["statistical_edge"] * max(0.0, 1.0 - dm_p)

        oos_n = int(row.get("OOS_Samples", 0))
        stab_pts = w["stability"] * min(1.0, oos_n / 50.0)
        interp_pts = w["interpretability"] * (1.0 if m_name in INTERPRETABLE_MODELS else 0.75)
        ready_pts = w["portfolio_readiness"] if (leakage_passed and cov >= 0.75 and oos_n >= 30) else 0.3 * w["portfolio_readiness"]

        sci = round(float(np.clip(pit_pts + cal_pts + acc_pts + sig_pts + 0.5 * stab_pts, 0.0, 75.0)), 1)
        ops = round(float(np.clip(0.5 * stab_pts + interp_pts + ready_pts, 0.0, 25.0)), 1)
        tot = round(float(np.clip(sci + ops, 0.0, 100.0)), 1)
        return sci, ops, tot

    def score_row(self, row: pd.Series, best_rmse: float, worst_rmse: float, leakage_passed: bool) -> float:
        return self.score_components(row, best_rmse, worst_rmse, leakage_passed)[2]

class GovernanceDecisionEngine:
    """Applies Investment Committee promotion, lifecycle classification & retirement rules."""

    def __init__(self, min_oos_samples: int = 30, min_coverage: float = 0.75):
        self.min_oos_samples = int(min_oos_samples)
        self.min_coverage = float(min_coverage)

    def decide(self, row: pd.Series, leakage_passed: bool) -> tuple[str, str, list[str], list[str], str]:
        m_name = str(row["Model"])
        oos_n = int(row.get("OOS_Samples", 0))
        cov = float(row.get("Coverage_90pct", 0.0))
        dm_stat = float(row.get("DM_Stat_vs_RW", 0.0))
        dm_p = float(row.get("DM_p_value", 1.0))
        beats_rw = bool(row.get("Beats_RW_5pct", False))

        pros = ["Zero PIT leakage"] if leakage_passed else []
        cons = [] if leakage_passed else ["Failed PIT leakage audit"]

        if m_name == "RandomWalk":
            pros.append("Martingale hurdle benchmark")
        elif beats_rw:
            pros.append(f"Beats RW statistically (DM p={dm_p:.4f})")
        else:
            cons.append(f"No significant DM edge vs RW (p={dm_p:.4f})")

        if cov >= self.min_coverage:
            pros.append(f"Well-calibrated intervals ({cov*100:.1f}% >= {self.min_coverage*100:.0f}%)")
        else:
            cons.append(f"Interval under-coverage ({cov*100:.1f}% < {self.min_coverage*100:.0f}%)")

        if oos_n < self.min_oos_samples:
            cons.append(f"Small OOS sample ({oos_n} < {self.min_oos_samples})")

        if not leakage_passed or oos_n < self.min_oos_samples:
            return "REJECTED_FOR_PRODUCTION", "Retired", pros, cons, "Retire or redesign; fails foundational PIT/sample gate."
        if m_name == "RandomWalk":
            return "APPROVED", "Production Benchmark", pros, cons, "Cleared as active production martingale benchmark."
        if beats_rw and cov >= self.min_coverage:
            return "APPROVED", "Production Candidate", pros, cons, "Cleared for production portfolio allocation."
        if beats_rw and cov < self.min_coverage:
            return "CONDITIONAL_APPROVAL", "Development Candidate", pros, cons, "Strong point accuracy; apply conformal variance recalibration."
        if cov < 0.70:
            return "REJECTED_FOR_PRODUCTION", "Retired", pros, cons, "Retire or redesign; interval coverage below 70% floor."
        if dm_stat < 0.0 and cov >= self.min_coverage:
            return "REJECTED_FOR_PRODUCTION", "Research Candidate", pros, cons, "Retain in research lab; improves point RMSE but lacks SPA significance."
        return "REJECTED_FOR_PRODUCTION", "Development Candidate", pros, cons, "Retain in development sandbox; insufficient out-of-sample edge."

def classify_research_quality_tier(score: float) -> str:
    if score >= 90.0:
        return "90-100: High Research Quality"
    if score >= 80.0:
        return "80-89: Strong Research Quality"
    if score >= 70.0:
        return "70-79: Moderate Research Quality"
    return "Below 70: Low Research Quality"

classify_confidence_tier = classify_research_quality_tier

class GovernanceReporter:
    """Generates tabular IC governance reports and persists immutable JSON registries."""

    @staticmethod
    def build_report(
        leaderboard_df: pd.DataFrame,
        leakage_passed: bool,
        scorer: GovernanceScorer,
        engine: GovernanceDecisionEngine,
    ) -> pd.DataFrame:
        best_rmse = float(leaderboard_df["RMSE"].min()) if "RMSE" in leaderboard_df.columns and not leaderboard_df.empty else 0.0
        worst_rmse = float(leaderboard_df["RMSE"].max()) if "RMSE" in leaderboard_df.columns and not leaderboard_df.empty else 1.0
        rows = []
        for _, r in leaderboard_df.iterrows():
            sci_s, ops_s, score = scorer.score_components(r, best_rmse, worst_rmse, leakage_passed)
            status, lifecycle, pros, cons, rec = engine.decide(r, leakage_passed)
            rows.append({
                "Model": str(r["Model"]),
                "Confidence_Score": score,
                "Scientific_Validation_Score": sci_s,
                "Operational_Readiness_Score": ops_s,
                "Research_Quality_Tier": classify_research_quality_tier(score),
                "Inventory_Role": "Champion" if str(r["Model"]) == "RandomWalk" else "Challenger",
                "Model_Lifecycle": lifecycle,
                "Model_Owner": "Macro Quant Research",
                "Review_Frequency": "Quarterly",
                "Retirement_Trigger": "63d Cov < 70% or PSI > 0.25",
                "Governance_Status": status,
                "Pros": "; ".join(pros) if pros else "None",
                "Cons": "; ".join(cons) if cons else "None",
                "IC_Recommendation": rec,
                "Reviewed_UTC": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            })
        return pd.DataFrame(rows).sort_values("Confidence_Score", ascending=False).reset_index(drop=True)

def compute_model_confidence_score(
    row: pd.Series,
    best_rmse: float,
    worst_rmse: float,
    leakage_passed: bool,
    nominal_coverage: float = 0.90,
    weights: dict[str, float] | None = None,
) -> float:
    return GovernanceScorer(weights=weights, nominal_coverage=nominal_coverage).score_row(row, best_rmse, worst_rmse, leakage_passed)

def select_research_and_production_winners(leaderboard_df: pd.DataFrame, governance_df: pd.DataFrame) -> dict:
    research_winner = str(leaderboard_df.sort_values("RMSE").iloc[0]["Model"]) if not leaderboard_df.empty else "None"
    approved = governance_df[governance_df["Governance_Status"] == "APPROVED"]
    prod_winner = str(approved.sort_values("Confidence_Score", ascending=False).iloc[0]["Model"]) if not approved.empty else "RandomWalk"
    return {"research_winner": research_winner, "production_winner": prod_winner}

def evaluate_model_governance(
    leaderboard_df: pd.DataFrame,
    leakage_passed: bool,
    min_oos_samples: int = 30,
    min_coverage: float = 0.75,
) -> pd.DataFrame:
    return GovernanceReporter.build_report(
        leaderboard_df=leaderboard_df,
        leakage_passed=leakage_passed,
        scorer=GovernanceScorer(),
        engine=GovernanceDecisionEngine(min_oos_samples=min_oos_samples, min_coverage=min_coverage),
    )

def save_governance_registry(registry_path: str, governance_df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(registry_path) or ".", exist_ok=True)
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(governance_df.to_dict(orient="records"), f, indent=2)

MODEL_COMPLEXITY_SPECS = {
    "RandomWalk":        (1,  "1 ms",   "Very Low", "Minimal"),
    "ARIMA_111":         (3,  "4 ms",   "Low",      "Low"),
    "VAR_YieldCurve":    (12, "6 ms",   "Low",      "Low"),
    "Kalman_StateSpace": (4,  "7 ms",   "Medium",   "Low-Medium"),
    "GJR_GARCH_t":       (5,  "18 ms",  "Medium",   "Medium"),
    "Ridge_Macro":       (8,  "2 ms",   "Low",      "Low"),
    "Bayesian_Ridge":    (9,  "5 ms",   "Medium",   "Low-Medium"),
    "Bayesian_TVP":      (9,  "280 ms", "High",     "High (Drift Sensitivity)"),
    "GBDT_Macro":        (150,"14 ms",  "High",     "High (Overfit Risk)"),
}

def build_model_complexity_table(leaderboard_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in leaderboard_df.iterrows():
        m = str(r["Model"])
        params, inf_ms, comp, risk = MODEL_COMPLEXITY_SPECS.get(m, (10, "10 ms", "Medium", "Medium"))
        rows.append({
            "Model": m,
            "OOS_RMSE": round(float(r.get("RMSE", 0.0)), 4),
            "Parameters": params,
            "Inference_Latency": inf_ms,
            "Complexity_Score": comp,
            "Deployment_Risk": risk,
        })
    return pd.DataFrame(rows)

def build_evidence_matrix(
    leaderboard_df: pd.DataFrame,
    governance_df: pd.DataFrame,
    spa_summary: dict | None = None,
) -> pd.DataFrame:
    winners = select_research_and_production_winners(leaderboard_df, governance_df)
    rw_name = winners["production_winner"]
    res_name = winners["research_winner"]
    spa = spa_summary or {}

    def _row(m: str) -> pd.Series:
        sub = leaderboard_df[leaderboard_df["Model"] == m]
        return sub.iloc[0] if not sub.empty else pd.Series(dtype=float)

    r_prod = _row(rw_name)
    r_res = _row(res_name)
    best_rmse = float(leaderboard_df["RMSE"].min()) if not leaderboard_df.empty else 0.0
    best_mae = float(leaderboard_df["MAE"].min()) if "MAE" in leaderboard_df.columns and not leaderboard_df.empty else 0.0

    def _mark(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    return pd.DataFrame([
        {"Evidence_Criterion": "1. Lowest Point RMSE",        rw_name: _mark(float(r_prod.get("RMSE", 9)) <= best_rmse + 1e-6), res_name: _mark(float(r_res.get("RMSE", 9)) <= best_rmse + 1e-6)},
        {"Evidence_Criterion": "2. Lowest Point MAE",         rw_name: _mark(float(r_prod.get("MAE", 9)) <= best_mae + 1e-6),   res_name: _mark(float(r_res.get("MAE", 9)) <= best_mae + 1e-6)},
        {"Evidence_Criterion": "3. 90% Interval Calibration", rw_name: _mark(float(r_prod.get("Coverage_90pct", 0)) >= 0.75),     res_name: _mark(float(r_res.get("Coverage_90pct", 0)) >= 0.75)},
        {"Evidence_Criterion": "4. Pairwise DM Edge (p<0.05)",rw_name: "BENCHMARK",                                              res_name: _mark(bool(r_res.get("Beats_RW_5pct", False)))},
        {"Evidence_Criterion": "5. Hansen SPA Data-Snooping", rw_name: "BENCHMARK",                                              res_name: _mark(bool(spa.get("survives_data_snooping_5pct", False)))},
        {"Evidence_Criterion": "6. Lifecycle Stage",          rw_name: "Production Benchmark",                                   res_name: "Research Candidate" if res_name != rw_name else "Production Benchmark"},
    ])
