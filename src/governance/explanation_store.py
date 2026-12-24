"""Explanation store: one tamper-evident record per scored customer (Charter: transparency and accountability).

Each record holds what an auditor needs to re-check a decision later: explanation ID, time, pseudonymous key, model
version and MLflow run, score, threshold, flag, the SHAP contributions, the reasons shown to the agent and a SHA-256
fingerprint of the inputs. Raw usage values are NOT stored (data minimisation). Agent overrides are appended to a
second table; nothing is updated in place. Each row carries the hash of the previous row, so an edit or a deletion
in the middle of the table is detected by ``verify_chain``.

Storage is SQLite (RR_EXPLANATION_DB). Retention follows the audit zone: 1,095 days (configs/access_policy.yaml).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

OVERRIDE_REASONS = ("already_resolved", "recent_contact", "customer_request", "vulnerable_customer",
                    "reason_not_credible", "other")
_LOCK = threading.Lock()
_DDL = """
CREATE TABLE IF NOT EXISTS explanations(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, explanation_id TEXT UNIQUE NOT NULL, created_utc TEXT NOT NULL,
  payload TEXT NOT NULL, prev_hash TEXT NOT NULL, row_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS overrides(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, explanation_id TEXT NOT NULL, created_utc TEXT NOT NULL,
  payload TEXT NOT NULL, prev_hash TEXT NOT NULL, row_hash TEXT NOT NULL);
"""


def _path() -> Path:
    return Path(os.environ.get("RR_EXPLANATION_DB", "logs/explanation_store.db"))


def _connect() -> sqlite3.Connection:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    con.executescript(_DDL)
    return con


def _hash(prev: str, payload: str) -> str:
    return hashlib.sha256((prev + payload).encode()).hexdigest()


def _append(con: sqlite3.Connection, table: str, explanation_id: str, record: dict) -> None:
    last = con.execute(f"SELECT row_hash FROM {table} ORDER BY seq DESC LIMIT 1").fetchone()
    prev = last[0] if last else "genesis"
    payload = json.dumps(record, sort_keys=True)
    con.execute(f"INSERT INTO {table}(explanation_id, created_utc, payload, prev_hash, row_hash) VALUES (?,?,?,?,?)",
                (explanation_id, record["created_utc"], payload, prev, _hash(prev, payload)))


def input_fingerprint(fields: dict) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()


def save_many(records: list[dict]) -> list[str]:
    """Append records and return their new explanation IDs."""
    ids, now = [], datetime.now(UTC).isoformat(timespec="seconds")
    with _LOCK, _connect() as con:
        for r in records:
            eid = uuid.uuid4().hex
            _append(con, "explanations", eid, {"explanation_id": eid, "created_utc": now, **r})
            ids.append(eid)
    con.close()
    return ids


def get(explanation_id: str) -> dict | None:
    with _connect() as con:
        row = con.execute("SELECT payload FROM explanations WHERE explanation_id=?", (explanation_id,)).fetchone()
        ov = con.execute("SELECT payload FROM overrides WHERE explanation_id=? ORDER BY seq",
                         (explanation_id,)).fetchall()
    con.close()
    return None if row is None else {**json.loads(row[0]), "overrides": [json.loads(o[0]) for o in ov]}


def add_override(explanation_id: str, decision: str, reason: str) -> dict:
    if get(explanation_id) is None:
        raise KeyError(explanation_id)
    record = {"explanation_id": explanation_id, "decision": decision, "reason": reason,
              "created_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    with _LOCK, _connect() as con:
        _append(con, "overrides", explanation_id, record)
    con.close()
    return record


def verify_chain() -> dict:
    """Recompute every hash. ``intact`` is False if any stored row was edited, or removed from the middle."""
    out = {}
    with _connect() as con:
        for table in ("explanations", "overrides"):
            rows = con.execute(f"SELECT payload, prev_hash, row_hash FROM {table} ORDER BY seq").fetchall()
            prev = rows[0][1] if rows else "genesis"     # after a retention purge the chain starts later
            ok = True
            for payload, p, h in rows:
                ok = ok and p == prev and h == _hash(p, payload)
                prev = h
            out[table] = {"rows": len(rows), "intact": ok}
    con.close()
    return out


def purge(days: int = 1095) -> int:
    """Delete records older than the retention period (oldest first, so the remaining chain still verifies)."""
    cut = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
    with _LOCK, _connect() as con:
        n = sum(con.execute(f"DELETE FROM {t} WHERE created_utc < ?", (cut,)).rowcount
                for t in ("explanations", "overrides"))
    con.close()
    return n
