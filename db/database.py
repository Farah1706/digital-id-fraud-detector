"""Parameterized, local audit storage and time/scope-isolated history queries."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import config

JSON_FIELDS = ("reasons", "policy_reasons", "validation_errors", "evidence_json")
HISTORY_COLUMNS = "attempt_id,timestamp,user_id,username,ip_address,device_id,login_success,phone,document_sha256,document_phash,decision,total_risk,source"
HISTORY_SELECT = "rowid AS _insert_id," + HISTORY_COLUMNS


def initialize(conn: sqlite3.Connection) -> None:
    conn.executescript((config.PROJECT_ROOT / "schema.sql").read_text(encoding="utf-8"))
    # Existing shipped databases predate active camera liveness.  Migrate only
    # the fixed, allowlisted scalar columns; no image or biometric payload is
    # ever introduced by this compatibility path.
    existing = {row[1] for row in conn.execute("PRAGMA table_info(attempts)")}
    for name, sql_type, default in (
        ("liveness_mode", "TEXT", "'simulated_upload'"),
        ("liveness_challenge", "TEXT", "NULL"),
        ("liveness_duration_ms", "REAL", "0"),
        ("liveness_reason", "TEXT", "NULL"),
    ):
        if name not in existing:
            conn.execute(f"ALTER TABLE attempts ADD COLUMN {name} {sql_type} DEFAULT {default}")
    conn.commit()


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    path = path if path is not None else config.DB_PATH
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=config.DATABASE_TIMEOUT_SECONDS, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute(f"PRAGMA busy_timeout={int(config.DATABASE_TIMEOUT_SECONDS * 1000)}")
    initialize(conn)
    return conn


def _decode(row: sqlite3.Row | dict | None) -> dict | None:
    if row is None:
        return None
    result = dict(row)
    for field in JSON_FIELDS:
        raw = result.get(field)
        if isinstance(raw, str):
            try:
                result[field] = json.loads(raw)
            except (ValueError, TypeError):
                result[field] = {} if field == "evidence_json" else []
    result["evidence"] = result.get("evidence_json", {})
    return result


def _has_evaluation_runs(conn: sqlite3.Connection) -> bool:
    """Return whether replay-run processing metadata is available.

    The shipped database creates ``evaluation_runs`` lazily when a replay is
    executed.  Keeping this check local lets fresh and in-memory test databases
    use the same history API without inventing a replay timestamp.
    """
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='evaluation_runs'"
    ).fetchone() is not None


def insert_attempt(conn: sqlite3.Connection, event: dict, *, commit: bool = True) -> None:
    """Persist only schema fields; uploaded bytes/face tensors are never columns."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(attempts)")}
    record = {key: value for key, value in event.items() if key in columns}
    for field in JSON_FIELDS:
        if field in record and not isinstance(record[field], str):
            record[field] = json.dumps(record[field], ensure_ascii=False, allow_nan=False)
    keys = list(record)
    if not keys:
        raise ValueError("Attempt contains no persistable fields")
    conn.execute(
        f"INSERT INTO attempts ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})",
        [record[key] for key in keys],
    )
    if commit:
        conn.commit()


def list_attempts(conn: sqlite3.Connection, limit: int = 500, decision: str | None = None,
                  run_id: str | None = None, history_scope: str | None = None,
                  source: str | None = None) -> list[dict]:
    filters, params = [], []
    for key, value in (("decision", decision), ("run_id", run_id), ("history_scope", history_scope), ("source", source)):
        if value is not None:
            filters.append(f"attempts.{key} = ?")
            params.append(value)
    where = " WHERE " + " AND ".join(filters) if filters else ""
    params.append(max(1, min(int(limit), 100_000)))
    if _has_evaluation_runs(conn):
        # Replay timestamps are the generated event time (often historical),
        # while ``created_utc`` is when that run was processed.  Use the latter
        # for list recency and retain both values for the Analyst presentation.
        query = ("SELECT attempts.rowid AS _insert_id, attempts.*, "
                 "CASE WHEN attempts.source='replay' THEN evaluation_runs.created_utc "
                 "ELSE attempts.timestamp END AS processed_at "
                 "FROM attempts LEFT JOIN evaluation_runs "
                 "ON evaluation_runs.run_id = attempts.run_id" + where +
                 " ORDER BY processed_at DESC, attempts.rowid DESC LIMIT ?")
    else:
        query = ("SELECT rowid AS _insert_id,*, "
                 "CASE WHEN source='replay' THEN NULL ELSE timestamp END AS processed_at "
                 f"FROM attempts{where} ORDER BY timestamp DESC,rowid DESC LIMIT ?")
    rows = conn.execute(query, params)
    return [_decode(row) for row in rows]


def get_attempt(conn: sqlite3.Connection, attempt_id: str) -> dict | None:
    if _has_evaluation_runs(conn):
        query = ("SELECT attempts.rowid AS _insert_id, attempts.*, "
                 "CASE WHEN attempts.source='replay' THEN evaluation_runs.created_utc "
                 "ELSE attempts.timestamp END AS processed_at "
                 "FROM attempts LEFT JOIN evaluation_runs "
                 "ON evaluation_runs.run_id = attempts.run_id "
                 "WHERE attempts.attempt_id=?")
    else:
        query = ("SELECT rowid AS _insert_id,*, "
                 "CASE WHEN source='replay' THEN NULL ELSE timestamp END AS processed_at "
                 "FROM attempts WHERE attempt_id=?")
    return _decode(conn.execute(query, (attempt_id,)).fetchone())


def _causal_time_clause(event: dict, *, column: str = "timestamp") -> tuple[str, list[Any]]:
    """Return an as-of predicate that orders same-second rows by SQLite rowid."""
    insert_id = event.get("_insert_id")
    if insert_id is not None:
        try:
            insert_id = int(insert_id)
        except (TypeError, ValueError):
            insert_id = None
    if insert_id is not None:
        return f"({column} < ? OR ({column} = ? AND rowid <= ?))", [event["timestamp"], event["timestamp"], insert_id]
    return f"{column} <= ?", [event["timestamp"]]


def recent_history(conn: sqlite3.Connection, event: dict, field: str, window_seconds: int) -> list[dict]:
    if field not in {"ip_address", "device_id"}:
        raise ValueError("Unsupported history field")
    value = event.get(field)
    if not value:
        return []
    end = event["timestamp"]
    try:
        start_date = datetime.fromisoformat(end) - timedelta(seconds=window_seconds)
    except OverflowError:
        start_date = datetime.min
    start = start_date.isoformat(timespec="seconds")
    causal_sql, causal_params = _causal_time_clause(event)
    rows = conn.execute(
        f"SELECT {HISTORY_SELECT} FROM attempts WHERE history_scope=? AND {field}=? "
        f"AND timestamp>=? AND {causal_sql} AND attempt_id!=? ORDER BY timestamp,rowid",
        [event.get("history_scope", "interactive"), value, start, *causal_params, event.get("attempt_id", "")],
    )
    return [dict(row) for row in rows]


def matching_history(conn: sqlite3.Connection, event: dict, field: str, limit: int | None = None) -> list[dict]:
    if field not in {"phone", "device_id", "document_sha256"}:
        raise ValueError("Unsupported matching field")
    if not event.get(field):
        return []
    causal_sql, causal_params = _causal_time_clause(event)
    sql = (f"SELECT {HISTORY_SELECT} FROM attempts WHERE history_scope=? AND {field}=? "
           f"AND {causal_sql} AND attempt_id!=? ORDER BY timestamp DESC,rowid DESC")
    params: list[Any] = [event.get("history_scope", "interactive"), event[field], *causal_params, event.get("attempt_id", "")]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(max(1, int(limit)))
    return [dict(row) for row in conn.execute(sql, params)]


def identity_count(conn: sqlite3.Connection, event: dict, field: str) -> int:
    identities = {row["user_id"] for row in matching_history(conn, event, field) if row["user_id"]}
    if event.get(field) and event.get("user_id"):
        identities.add(event["user_id"])
    return len(identities)


def document_hash_history(conn: sqlite3.Connection, event: dict) -> list[dict]:
    causal_sql, causal_params = _causal_time_clause(event)
    rows = conn.execute(
        "SELECT rowid AS _insert_id,attempt_id,timestamp,user_id,document_sha256,document_phash, "
        "json_extract(evidence_json, '$.document.detail_hash') AS document_detail_hash FROM attempts "
        "WHERE history_scope=? AND document_phash IS NOT NULL AND user_id IS NOT NULL "
        f"AND user_id!=? AND {causal_sql} AND attempt_id!=? ORDER BY timestamp DESC,rowid DESC",
        [event.get("history_scope", "interactive"), event.get("user_id", ""), *causal_params, event.get("attempt_id", "")],
    )
    return [dict(row) for row in rows]


def evidence_timeline(conn: sqlite3.Connection, event: dict, limit: int = 10) -> list[dict]:
    """Bound credential evidence to its own windows; include recent matching reuse."""
    limit = max(1, min(int(limit), config.TIMELINE_LIMIT))
    candidates: dict[str, dict] = {}
    for field, window in (("ip_address", config.IP_WINDOW_SECONDS), ("device_id", config.DEVICE_WINDOW_SECONDS)):
        for row in recent_history(conn, event, field, window):
            row["relationship"] = "same IP" if field == "ip_address" else "same device"
            candidates[row["attempt_id"]] = row
    for field, label in (("phone", "shared phone"), ("device_id", "shared identity device"), ("document_sha256", "same document")):
        for row in matching_history(conn, event, field, limit=limit):
            if row.get("user_id") != event.get("user_id"):
                row["relationship"] = label
                candidates[row["attempt_id"]] = row
    evidence = event.get("evidence_json", event.get("evidence", {}))
    if isinstance(evidence, str):
        try:
            evidence = json.loads(evidence)
        except ValueError:
            evidence = {}
    for match in evidence.get("synthetic", {}).get("near_document_matches", [])[:limit]:
        causal_sql, causal_params = _causal_time_clause(event)
        row = conn.execute(f"SELECT {HISTORY_SELECT} FROM attempts WHERE attempt_id=? AND history_scope=? AND {causal_sql}",
                           [match.get("attempt_id"), event.get("history_scope", "interactive"), *causal_params]).fetchone()
        if row:
            candidates[row["attempt_id"]] = dict(row, relationship="similar document")
    current = {key: event.get(key) for key in HISTORY_COLUMNS.split(",")}
    current["relationship"] = "current attempt"
    candidates.pop(event["attempt_id"], None)
    prior = sorted(candidates.values(), key=lambda row: (row["timestamp"], row["attempt_id"]))
    # Current attempt is always the final timeline item, even at identical timestamps.
    return (prior[-(limit - 1):] if limit > 1 else []) + [current]


def list_runs(conn: sqlite3.Connection) -> list[dict]:
    return [dict(row) for row in conn.execute(
        "SELECT run_id,history_scope,COUNT(*) AS attempt_count,MIN(timestamp) AS started_at,"
        "MAX(timestamp) AS ended_at FROM attempts WHERE run_id IS NOT NULL "
        "GROUP BY run_id,history_scope ORDER BY MAX(rowid) DESC")]


def frozen_final_runs(conn: sqlite3.Connection) -> list[str]:
    """Run IDs of consumed final tests, whose evidence must survive maintenance."""
    try:
        return [row[0] for row in conn.execute(
            "SELECT run_id FROM evaluation_runs WHERE split='final-test'")]
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return []
        raise


def clear_generated_data(conn: sqlite3.Connection, *, confirmed: bool = False,
                         run_id: str | None = None) -> int:
    """Explicit opt-in only; interactive audit history can never be cleared here.

    A final test is consumed once and cannot be rerun, so its scored attempts are
    protected. Removing them would leave a frozen result that no longer has the
    records behind it. Naming that run explicitly is still refused.
    """
    if not confirmed:
        raise ValueError("Explicit confirmation is required to clear generated demo data")
    protected = frozen_final_runs(conn)
    if run_id is not None and run_id in protected:
        raise ValueError("A consumed final-test run is frozen evidence and cannot be cleared")
    sql = "DELETE FROM attempts WHERE source IN ('replay','demo')"
    args: list[str] = []
    if run_id is not None:
        sql += " AND run_id=?"
        args.append(run_id)
    if protected:
        sql += f" AND (run_id IS NULL OR run_id NOT IN ({','.join('?' for _ in protected)}))"
        args.extend(protected)
    cursor = conn.execute(sql, args)
    conn.commit()
    return cursor.rowcount
