"""Privacy audit logging and role-based access control (Module 3, Section 6).

Every read, write, transformation and access decision is written as one JSON line to
logs/privacy_audit.jsonl using the standard-library ``logging`` module. Records never
contain customer-level values: only dataset names, row/column counts, removed columns
and a SHA-256 fingerprint of the output so any step can be re-verified later.
"""
from __future__ import annotations

import functools
import getpass
import hashlib
import json
import logging
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

AUDIT_PATH = Path(os.environ.get("RR_AUDIT_LOG", "logs/privacy_audit.jsonl"))
POLICY_PATH = Path(os.environ.get("RR_ACCESS_POLICY", "configs/access_policy.yaml"))
RUN_ID = os.environ.get("RR_RUN_ID", uuid.uuid4().hex[:12])


class _JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(record.msg, default=str)


def get_audit_logger(path: Path | None = None) -> logging.Logger:
    """Return the append-only audit logger, creating the log file if needed."""
    path = Path(path or AUDIT_PATH)
    logger = logging.getLogger(f"retainright.audit.{path}")
    if not logger.handlers:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        handler.setFormatter(_JsonLineFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def fingerprint(df: pd.DataFrame) -> str:
    """Order-sensitive SHA-256 of a DataFrame's contents (used for lineage and tamper checks)."""
    row_hashes = pd.util.hash_pandas_object(df, index=False).values
    return hashlib.sha256(row_hashes.tobytes() + ",".join(map(str, df.columns)).encode()).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_event(event: str, *, role: str, dataset: str, purpose: str = "churn_retention_analytics",
                status: str = "success", **details) -> dict:
    """Write one audit record and return it."""
    record = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_id": RUN_ID,
        "actor": os.environ.get("RR_ACTOR", getpass.getuser()),
        "role": role,
        "event": event,
        "dataset": dataset,
        "purpose": purpose,
        "status": status,
        **details,
    }
    get_audit_logger().info(record)
    return record


def load_policy(path: Path | None = None) -> dict:
    with open(path or POLICY_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def check_access(role: str, zone: str, action: str, policy: dict | None = None) -> bool:
    """Default-deny check against configs/access_policy.yaml. Every decision is logged."""
    policy = policy or load_policy()
    allowed = action in (policy.get("roles", {}).get(role) or {}).get(zone, [])
    audit_event("access_check", role=role, dataset=zone, action=action,
                status="granted" if allowed else "denied")
    return allowed


def require_access(role: str, zone: str, action: str, policy: dict | None = None) -> None:
    if not check_access(role, zone, action, policy):
        raise PermissionError(f"role '{role}' may not {action} zone '{zone}'")


def audited(step: str, *, role: str = "pipeline_service", zone: str = "interim"):
    """Decorator: log rows/columns in and out, removed columns, duration and output fingerprint."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(df: pd.DataFrame, *args, **kwargs):
            t0 = time.perf_counter()
            result = func(df, *args, **kwargs)
            out = result[0] if isinstance(result, tuple) else result
            audit_event(
                "transform", role=role, dataset=zone, step=step,
                rows_in=len(df), rows_out=len(out),
                cols_in=int(df.shape[1]), cols_out=int(out.shape[1]),
                columns_removed=sorted(set(df.columns) - set(out.columns)),
                columns_added=sorted(set(out.columns) - set(df.columns)),
                output_sha256=fingerprint(out),
                seconds=round(time.perf_counter() - t0, 3),
            )
            return result

        return wrapper

    return decorator
