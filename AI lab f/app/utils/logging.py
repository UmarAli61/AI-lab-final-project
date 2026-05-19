"""
logging.py
Audit logger — writes every gateway decision to a JSONL file.
Each line is a complete JSON record for full auditability.
"""

import json
import os
from datetime import datetime


class AuditLogger:
    def __init__(self, log_file: str = "results/audit_log.jsonl", enabled: bool = True):
        self.enabled = enabled
        self.log_file = log_file
        if enabled:
            # Resolve relative paths relative to current working directory or absolute
            os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)

    def log(self, record: dict):
        """Append one audit record to the JSONL log file."""
        if not self.enabled:
            return
        record["timestamp"] = datetime.utcnow().isoformat() + "Z"
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_logs(self, last_n: int = 10) -> list:
        """Read last N log entries."""
        if not os.path.exists(self.log_file):
            return []
        with open(self.log_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        records = []
        for line in lines[-last_n:]:
            try:
                records.append(json.loads(line.strip()))
            except Exception:
                pass
        return records
