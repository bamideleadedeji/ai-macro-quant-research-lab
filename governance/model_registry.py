import json
import os
from datetime import datetime, timezone
import pandas as pd

def evaluate_model_governance(
    leaderboard_df: pd.DataFrame,
    leakage_passed: bool,
    min_oos_samples: int = 30,
    min_coverage: float = 0.75,
) -> pd.DataFrame:
    """
    Institutional Model Governance Gate with Investment Committee Pros, Cons & Actionable Rationale.
    """
    rows = []
    for _, r in leaderboard_df.iterrows():
        m_name = str(r["Model"])
        oos_n = int(r.get("OOS_Samples", 0))
        cov = float(r.get("Coverage_90pct", 0.0))
        dm_p = float(r.get("DM_p_value", 1.0))
        beats_rw = bool(r.get("Beats_RW_5pct", False))

        pros, cons = [], []
        if leakage_passed:
            pros.append("Zero PIT leakage")
        else:
            cons.append("Failed PIT leakage audit")

        if m_name == "RandomWalk":
            pros.append("Martingale hurdle benchmark")
        elif beats_rw:
            pros.append(f"Beats RW statistically (DM p={dm_p:.4f})")
        else:
            cons.append(f"No significant DM edge vs RW (p={dm_p:.4f})")

        if cov >= min_coverage:
            pros.append(f"Well-calibrated intervals ({cov*100:.1f}% >= {min_coverage*100:.0f}%)")
        else:
            cons.append(f"Interval under-coverage ({cov*100:.1f}% < {min_coverage*100:.0f}%)")

        if oos_n < min_oos_samples:
            cons.append(f"Small OOS sample ({oos_n} < {min_oos_samples})")

        if not leakage_passed or oos_n < min_oos_samples:
            status = "REJECTED_FOR_PRODUCTION"
            rec = "Fix data provenance or expand OOS sample window."
        elif (m_name == "RandomWalk" or beats_rw) and cov >= min_coverage:
            status = "APPROVED"
            rec = "Cleared for production portfolio allocation."
        elif beats_rw and cov < min_coverage:
            status = "CONDITIONAL_APPROVAL"
            rec = "Strong point accuracy; apply conformal variance recalibration before live sizing."
        else:
            status = "REJECTED_FOR_PRODUCTION"
            rec = "Retain in research sandbox; insufficient out-of-sample edge over benchmark."

        rows.append({
            "Model": m_name,
            "Governance_Status": status,
            "Pros": "; ".join(pros) if pros else "None",
            "Cons": "; ".join(cons) if cons else "None",
            "IC_Recommendation": rec,
            "Reviewed_UTC": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        })
    return pd.DataFrame(rows)

def save_governance_registry(registry_path: str, governance_df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(registry_path) or ".", exist_ok=True)
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(governance_df.to_dict(orient="records"), f, indent=2)
