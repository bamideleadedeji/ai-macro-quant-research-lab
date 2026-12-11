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
    Institutional Principle #5 & #8:
    A model receives `APPROVED` governance status ONLY if:
      1. Point-in-time leakage audit passed (`leakage_passed == True`),
      2. Out-of-sample sample size >= `min_oos_samples`,
      3. Prediction-interval empirical coverage >= `min_coverage`, AND
      4. It either beats RandomWalk at 5% DM significance (`Beats_RW_5pct == True`) or is the RandomWalk baseline.
    """
    rows = []
    for _, r in leaderboard_df.iterrows():
        m_name = str(r["Model"])
        oos_n = int(r.get("OOS_Samples", 0))
        cov = float(r.get("Coverage_90pct", 0.0))
        beats_rw = bool(r.get("Beats_RW_5pct", False))

        reasons = []
        if not leakage_passed:
            reasons.append("FAILED_LEAKAGE_AUDIT")
        if oos_n < min_oos_samples:
            reasons.append(f"LOW_OOS_N({oos_n}<{min_oos_samples})")
        if cov < min_coverage:
            reasons.append(f"UNDER_COVERED({cov:.2f}<{min_coverage:.2f})")
        if m_name != "RandomWalk" and not beats_rw:
            reasons.append("NO_SIGNIFICANT_DM_EDGE_VS_RW")

        status = "APPROVED" if not reasons else "REJECTED_FOR_PRODUCTION"
        rows.append({
            "Model": m_name,
            "Governance_Status": status,
            "Audit_Notes": "PASS_ALL_GATES" if not reasons else "; ".join(reasons),
            "Reviewed_UTC": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        })
    return pd.DataFrame(rows)

def save_governance_registry(registry_path: str, governance_df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(registry_path) or ".", exist_ok=True)
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(governance_df.to_dict(orient="records"), f, indent=2)
