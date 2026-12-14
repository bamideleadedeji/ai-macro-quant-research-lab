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
    return hashlib.sha256(payload).hexdigest()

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

def log_experiment(*args, **kwargs):
    """Backward-compatible experiment logger supporting both dict and legacy positional/keyword signatures."""
    if len(args) == 1 and isinstance(args[0], dict):
        return log_experiment_record(args[0], archive_path=kwargs.get("archive_path", DEFAULT_ARCHIVE_PATH))
    log_dir = kwargs.get("log_dir") or (args[0] if len(args) > 0 and isinstance(args[0], str) and ("/" in args[0] or "\\" in args[0] or "tmp" in args[0].lower()) else "experiments/logs")
    exp_id = kwargs.get("experiment_id") or (args[1] if len(args) > 1 else (args[0] if len(args) > 0 else "EXP_LEGACY"))
    os.makedirs(log_dir, exist_ok=True)
    out_file = os.path.join(log_dir, f"{exp_id}.json")
    payload = {"experiment_id": exp_id, "logged_utc": datetime.now(timezone.utc).isoformat()}
    for k, v in kwargs.items():
        if k != "log_dir":
            payload[k] = v.to_dict(orient="records") if isinstance(v, pd.DataFrame) else v
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    return out_file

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
