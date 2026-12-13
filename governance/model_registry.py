"""
Governance Module: Modular 7-Pillar Scoring, Decision Engine & Auditable Registry
===================================================================================
Separates governance responsibilities cleanly into:
  1. `GovernanceScorer`         -> Computes deterministic 0-100 pillar scores
  2. `GovernanceDecisionEngine` -> Applies promotion, conditional approval & retirement rules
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

    def score_row(self, row: pd.Series, best_rmse: float, worst_rmse: float, leakage_passed: bool) -> float:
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

        return round(float(np.clip(pit_pts + cal_pts + acc_pts + sig_pts + stab_pts + interp_pts + ready_pts, 0.0, 100.0)), 1)

class GovernanceDecisionEngine:
    """Applies Investment Committee promotion and conditional-approval decision rules."""

    def __init__(self, min_oos_samples: int = 30, min_coverage: float = 0.75):
        self.min_oos_samples = int(min_oos_samples)
        self.min_coverage = float(min_coverage)

    def decide(self, row: pd.Series, leakage_passed: bool) -> tuple[str, list[str], list[str], str]:
        m_name = str(row["Model"])
        oos_n = int(row.get("OOS_Samples", 0))
        cov = float(row.get("Coverage_90pct", 0.0))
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
            return "REJECTED_FOR_PRODUCTION", pros, cons, "Fix data provenance or expand OOS sample window."
        if (m_name == "RandomWalk" or beats_rw) and cov >= self.min_coverage:
            return "APPROVED", pros, cons, "Cleared for production portfolio allocation."
        if beats_rw and cov < self.min_coverage:
            return "CONDITIONAL_APPROVAL", pros, cons, "Strong point accuracy; apply conformal variance recalibration before live sizing."
        return "REJECTED_FOR_PRODUCTION", pros, cons, "Retain in research sandbox; insufficient out-of-sample edge over benchmark."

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
            score = scorer.score_row(r, best_rmse, worst_rmse, leakage_passed)
            status, pros, cons, rec = engine.decide(r, leakage_passed)
            rows.append({
                "Model": str(r["Model"]),
                "Confidence_Score": score,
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
