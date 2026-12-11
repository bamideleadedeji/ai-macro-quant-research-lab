import hashlib
import json
import os
from datetime import datetime, timezone
import pandas as pd

def compute_config_hash(config_dict: dict) -> str:
    payload = json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]

def log_experiment_run(
    log_path: str,
    experiment_id: str,
    config_dict: dict,
    leaderboard_df: pd.DataFrame,
    leakage_passed: bool,
) -> dict:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "config_hash": compute_config_hash(config_dict),
        "leakage_audit_passed": bool(leakage_passed),
        "leaderboard": leaderboard_df.to_dict(orient="records"),
    }
    history = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append(record)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return record
