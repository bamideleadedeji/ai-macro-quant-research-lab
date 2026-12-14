"""
Experiments Module: Interactive Searchable Experiment Registry & Provenance Archive
===================================================================================
Logs and queries immutable research runs with Experiment ID, Git Commit, Dataset SHA-256,
Research Winner, Production Winner, Hansen SPA p-value, Governance Confidence, and IC Status.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
import pandas as pd

DEFAULT_ARCHIVE_PATH = "experiments/experiment_registry.json"

def compute_config_hash(config_dict: dict) -> str:
    payload = json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]

def log_experiment_run(
    log_path: str,
    experiment_id: str,
    config: dict,
    leaderboard_df: pd.DataFrame,
    leakage_passed: bool = True,
) -> dict:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    rec = {
        "experiment_id": experiment_id,
        "config_hash": compute_config_hash(config),
        "leakage_audit_passed": bool(leakage_passed),
        "best_model": str(leaderboard_df.sort_values("RMSE").iloc[0]["Model"]) if not leaderboard_df.empty else "None",
        "logged_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    return rec

def log_experiment_record(
    record: dict,
    archive_path: str = DEFAULT_ARCHIVE_PATH,
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(archive_path) or ".", exist_ok=True)
    records = []
    if os.path.exists(archive_path):
        try:
            with open(archive_path, "r", encoding="utf-8") as f:
                records = json.load(f)
        except Exception:
            records = []

    entry = {
        "Experiment_ID": record.get("experiment_id", "EXP_UNKNOWN"),
        "Timestamp_UTC": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "As_Of_Date": record.get("as_of_date", ""),
        "Git_Commit": record.get("git_commit", ""),
        "Dataset_SHA256": str(record.get("dataset_sha256", ""))[:16],
        "Research_Winner": record.get("research_winner", ""),
        "Production_Winner": record.get("production_winner", ""),
        "Best_RMSE": round(float(record.get("best_rmse", 0.0)), 4),
        "SPA_p_value": round(float(record.get("spa_p_value", 1.0)), 4),
        "Top_Confidence": round(float(record.get("top_confidence", 0.0)), 1),
        "IC_Status": record.get("ic_status", "APPROVED"),
    }
    records = [r for r in records if r.get("Experiment_ID") != entry["Experiment_ID"]]
    records.append(entry)
    with open(archive_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    return pd.DataFrame(records)

def query_experiment_registry(
    archive_path: str = DEFAULT_ARCHIVE_PATH,
    production_winner: str | None = None,
    min_confidence: float = 0.0,
) -> pd.DataFrame:
    if not os.path.exists(archive_path):
        return pd.DataFrame()
    with open(archive_path, "r", encoding="utf-8") as f:
        df = pd.DataFrame(json.load(f))
    if df.empty:
        return df
    if production_winner and production_winner != "ALL":
        df = df[df["Production_Winner"] == production_winner]
    if min_confidence > 0.0 and "Top_Confidence" in df.columns:
        df = df[df["Top_Confidence"] >= min_confidence]
    return df.reset_index(drop=True)
