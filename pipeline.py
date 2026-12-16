"""One inference path for interactive verification and generated replay traffic."""
from __future__ import annotations

import ipaddress
import math
import re
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from threading import RLock

import config
from db.database import get_attempt, insert_attempt
from detectors import credential_stuffing, document_fraud, face_verification, liveness, synthetic_identity
from detectors.risk_engine import apply_decision_policy, fuse

INPUT_FIELDS = {
    "attempt_id", "timestamp", "user_id", "username", "ip_address", "device_id",
    "login_success", "document_id", "document_path", "dob", "declared_age", "issue_date",
    "expiry_date", "phone", "nationality", "emirate", "liveness_state", "liveness_mode",
    "liveness_challenge", "liveness_duration_ms", "liveness_reason", "source",
    "history_scope", "run_id", "face_required",
}
_HISTORY_LOCK = RLock()


def _utc_timestamp(value, errors: list[str]) -> str:
    if value is None or value == "":
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc)
        return parsed.replace(tzinfo=None).isoformat(timespec="seconds")
    except (ValueError, TypeError, OverflowError):
        errors.append("Timestamp was invalid; current UTC time used for this audit record")
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _text(value, field: str, errors: list[str]) -> str | None:
    if value is None:
        return None
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        errors.append(f"{field} must be text")
        return None
    text = str(value).strip()
    if len(text) > config.MAX_FIELD_LENGTH:
        errors.append(f"{field} exceeds {config.MAX_FIELD_LENGTH} characters")
        return None
    if any(ord(char) < 32 for char in text):
        errors.append(f"{field} contains unsupported control characters")
        return None
    try:
        # SQLite accepts Unicode text, but lone UTF-16 surrogates cannot be
        # encoded safely and otherwise fail late during the INSERT.
        text.encode("utf-8", "strict")
    except UnicodeEncodeError:
        errors.append(f"{field} contains invalid Unicode text")
        return None
    return text or None


def normalize_event(raw: dict | None) -> tuple[dict, list[str]]:
    """Allowlist observed inputs; labels and caller-supplied risk/hash values are excluded."""
    errors = []
    if not isinstance(raw, dict):
        errors.append("Attempt input must be an object")
        raw = {}
    event = {key: raw[key] for key in INPUT_FIELDS if key in raw}
    for field in ("attempt_id", "user_id", "username", "ip_address", "device_id", "document_id",
                  "document_path", "phone", "nationality", "emirate", "run_id", "history_scope", "source",
                  "liveness_mode", "liveness_challenge", "liveness_reason"):
        event[field] = _text(event.get(field), field, errors)
    event["attempt_id"] = event.get("attempt_id") or str(uuid.uuid4())
    event["timestamp"] = _utc_timestamp(raw.get("timestamp"), errors)
    for field in ("user_id", "username", "ip_address", "device_id"):
        if not event.get(field):
            errors.append(f"{field} is required")
    if event.get("username"):
        event["username"] = event["username"].casefold()
    if event.get("phone"):
        event["phone"] = re.sub(r"[\s().-]", "", event["phone"])
    if event.get("ip_address"):
        try:
            event["ip_address"] = str(ipaddress.ip_address(event["ip_address"]))
        except ValueError:
            errors.append("ip_address is not a valid IPv4 or IPv6 address")
            event["ip_address"] = None
    login = event.get("login_success")
    if isinstance(login, bool) or (isinstance(login, int) and login in {0, 1}):
        event["login_success"] = int(login)
    else:
        errors.append("login_success must be true/false or 1/0")
        event["login_success"] = None
    for field in ("dob", "issue_date", "expiry_date"):
        value = event.get(field)
        try:
            if isinstance(value, datetime):
                value = value.date()
            event[field] = date.fromisoformat(str(value)).isoformat() if value else None
            if not event[field]:
                errors.append(f"{field} is required for identity consistency verification")
        except (ValueError, TypeError):
            errors.append(f"{field} must be a valid ISO date (YYYY-MM-DD)")
            event[field] = None
    age = event.get("declared_age")
    try:
        if isinstance(age, bool) or age is None or float(age) != int(age) or not 0 <= int(age) <= config.MAX_DECLARED_AGE:
            raise ValueError
        event["declared_age"] = int(age)
    except (ValueError, TypeError, OverflowError):
        event["declared_age"] = None
        errors.append(f"declared_age must be an integer from 0 to {config.MAX_DECLARED_AGE}")
    state = str(event.get("liveness_state", "UNCERTAIN")).upper()
    if state not in {"PASS", "UNCERTAIN", "FAIL"}:
        errors.append("liveness_state is invalid; simulation marked UNCERTAIN")
        state = "UNCERTAIN"
    event["liveness_state"] = state
    try:
        duration = float(raw.get("liveness_duration_ms", event.get("liveness_duration_ms", 0.0)) or 0.0)
        if not math.isfinite(duration) or duration < 0 or duration > 120_000:
            raise ValueError
        event["liveness_duration_ms"] = round(duration, 1)
    except (TypeError, ValueError, OverflowError):
        event["liveness_duration_ms"] = 0.0
        errors.append("liveness_duration_ms must be a finite duration from 0 to 120000 ms")
    event["source"] = event.get("source") if event.get("source") in {"interactive", "demo", "replay"} else "interactive"
    # Interactive active liveness is authorized by a one-use, server-issued
    # attestation. A caller cannot turn an uploaded still into an active PASS
    # by supplying a mode or state field.
    attestation = None
    if event["source"] == "interactive":
        try:
            from active_liveness import consume_attestation
            attestation = consume_attestation(raw.get("liveness_attestation"))
        except (ImportError, RuntimeError):
            attestation = None
        if attestation is not None:
            event["liveness_mode"] = "active_challenge"
            state = str(attestation.get("state", "UNAVAILABLE")).upper()
            # A challenge that ran out of time proves nothing either way, so it
            # is inconclusive rather than a liveness failure. Only a sequence
            # the subject demonstrably did not perform counts as FAIL, and even
            # that is a reason to step up, not a confirmation of fraud.
            state = {"VERIFIED": "PASS", "FAILED": "FAIL", "TIMED_OUT": "UNCERTAIN"}.get(state, state)
            if state not in {"PASS", "UNCERTAIN", "FAIL", "UNAVAILABLE"}:
                state = "UNAVAILABLE"
            event["liveness_state"] = state
            event["liveness_challenge"] = attestation.get("challenge")
            event["liveness_duration_ms"] = float(attestation.get("duration_ms", event.get("liveness_duration_ms", 0.0)) or 0.0)
            event["liveness_reason"] = attestation.get("reason")
        else:
            if str(raw.get("liveness_mode", "")).strip().lower() == "active_challenge":
                errors.append("Active liveness requires a valid one-use camera attestation; manual active state rejected")
                event["liveness_state"] = "UNCERTAIN"
            event["liveness_mode"] = "simulated_upload"
    elif event["source"] == "replay":
        event["liveness_mode"] = "simulated_replay"
    else:
        event["liveness_mode"] = "simulated_demo"
    if event["source"] == "interactive":
        event["history_scope"] = "interactive"
        event["run_id"] = None
        event["face_required"] = bool(config.FACE_REQUIRED)
    else:
        event["history_scope"] = event.get("history_scope") or event.get("run_id") or "demo"
        event["face_required"] = bool(raw.get("face_required", config.FACE_REQUIRED))
    return event, errors


def _safe_document_file(event: dict, errors: list[str]) -> bytes | None:
    """Replay may read generated files only inside this project's document/data tree."""
    path_value = event.get("document_path")
    if not path_value:
        return None
    try:
        path = Path(path_value)
        if not path.is_absolute():
            path = config.PROJECT_ROOT / path
        path = path.resolve()
        allowed_root = (config.PROJECT_ROOT / "data").resolve()
        if not path.is_relative_to(allowed_root):
            raise ValueError("Document file must be inside this project's data folder")
        if not path.is_file():
            raise ValueError("Referenced document file is unavailable")
        if path.stat().st_size > config.MAX_DOCUMENT_BYTES:
            raise ValueError(f"Document exceeds {config.MAX_DOCUMENT_BYTES} byte upload limit")
        event["document_path"] = str(path.relative_to(config.PROJECT_ROOT))
        return path.read_bytes()
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        event["document_path"] = None
        return None


def _public_face_evidence(result: dict) -> dict:
    """Allowlist non-biometric explanations even if a model adapter adds tensors later."""
    allowed = {"available", "status", "reason", "threshold", "match_threshold", "review_threshold",
               "threshold_provisional", "provisional", "model", "weights", "document_face_count",
               "selfie_face_count", "document_detection_confidence", "selfie_detection_confidence",
               "cosine_similarity", "simulated", "inference_ms", "device", "model_status",
               "document_usable_faces", "selfie_usable_faces", "method", "liveness"}
    evidence = result.get("evidence", {})
    return {key: value for key, value in evidence.items()
            if key in allowed and isinstance(value, (str, int, float, bool, type(None)))
            and not (isinstance(value, float) and not math.isfinite(value))}


def process_attempt(raw: dict | None, conn, document_bytes: bytes | None = None,
                    document_name: str | None = None, selfie_bytes: bytes | None = None) -> dict:
    """Serialize read-score-insert so concurrent sessions see committed history.

    The local lock protects a shared Streamlit connection; SQLite BEGIN IMMEDIATE
    also protects independent application processes against stale history reads.
    """
    started = time.perf_counter()
    with _HISTORY_LOCK:
        try:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            return _process_attempt(raw, conn, document_bytes, document_name, selfie_bytes, started)
        except Exception:
            conn.rollback()
            raise


def _process_attempt(raw: dict | None, conn, document_bytes: bytes | None,
                     document_name: str | None, selfie_bytes: bytes | None, started: float) -> dict:
    event, errors = normalize_event(raw)
    if get_attempt(conn, event["attempt_id"]):
        event["attempt_id"] = str(uuid.uuid4())
    if document_bytes is None and event.get("document_path"):
        document_bytes = _safe_document_file(event, errors)
        document_name = document_name or event.get("document_path")
    if document_bytes is not None and not isinstance(document_bytes, bytes):
        errors.append("Document content must be bytes")
        document_bytes = None
    if selfie_bytes is not None and not isinstance(selfie_bytes, bytes):
        errors.append("Selfie content must be bytes")
        selfie_bytes = None
    if document_bytes and len(document_bytes) > config.MAX_DOCUMENT_BYTES:
        errors.append(f"Document exceeds {config.MAX_DOCUMENT_BYTES} byte upload limit")
        document_bytes = None
    if selfie_bytes and len(selfie_bytes) > config.MAX_DOCUMENT_BYTES:
        errors.append(f"Selfie exceeds {config.MAX_DOCUMENT_BYTES} byte upload limit")
        selfie_bytes = None
    document = document_fraud.inspect_document(document_bytes, document_name)
    event["document_sha256"], event["document_phash"] = document.get("sha256"), document.get("phash")
    event['document_detail_hash'] = document.get('evidence', {}).get('detail_hash')
    credential_score, credential_reasons, credential_evidence = credential_stuffing.detect(event, conn)
    synthetic_score, synthetic_reasons, synthetic_evidence = synthetic_identity.detect(event, conn)
    liveness_risk, liveness_reasons, liveness_evidence = liveness.detect(event, conn)
    face = face_verification.verify(document_bytes, selfie_bytes)
    face_verdict = str(face.get("verdict", "UNAVAILABLE")).upper()
    if face_verdict not in {"MATCH", "MISMATCH", "UNCERTAIN", "UNAVAILABLE"}:
        face_verdict = "UNAVAILABLE"
    # Missing biometric evidence is never a fraud signal, regardless of adapter output.
    face_risk = 0.0 if face_verdict == "UNAVAILABLE" else float(face.get("risk", 0.0))
    face_similarity = face.get("similarity") if face_verdict != "UNAVAILABLE" else None
    if face_similarity is not None and (not isinstance(face_similarity, (float, int)) or not math.isfinite(face_similarity)):
        face_similarity = None
    biometric_score = max(face_risk, liveness_risk)
    document_score = float(document.get("score", 0.0))
    total, risk_decision = fuse(credential_score, synthetic_score, document_score, biometric_score)
    document_available = bool(document.get("evidence", {}).get("available", document.get("evidence", {}).get("readable", False)))
    decision, policy_reasons = apply_decision_policy(
        risk_decision, face_required=event["face_required"], face_verdict=face_verdict,
        document_available=document_available, validation_errors=errors,
    )
    evidence = {
        "credential": credential_evidence, "synthetic": synthetic_evidence,
        "document": document.get("evidence", {}), "liveness": liveness_evidence,
        "face": _public_face_evidence(face),
        "biometric": {"face_risk": face_risk, "liveness_risk": liveness_risk, "formula": "max(face_risk, liveness_risk)"},
        "fusion": {"base": max(credential_score, synthetic_score, document_score, biometric_score),
                   "suspicious_module_count": sum(value >= config.MODULE_SUSPICIOUS_THRESHOLD for value in
                       (credential_score, synthetic_score, document_score, biometric_score)),
                   "risk_decision": risk_decision},
        "policy": {"face_required": event["face_required"], "document_available": document_available,
                   "risk_decision": risk_decision, "final_decision": decision, "reasons": policy_reasons},
    }
    reason_groups = [(credential_score, credential_reasons), (synthetic_score, synthetic_reasons),
                     (document_score, document.get("reasons", [])), (liveness_risk, liveness_reasons),
                     (face_risk, face.get("reasons", []))]
    ordered_reasons = [reason for _, group in sorted(reason_groups, key=lambda item: item[0], reverse=True) for reason in group]
    event.update({
        "credential_score": credential_score, "synthetic_score": synthetic_score,
        "document_score": document_score, "liveness_risk": liveness_risk,
        "liveness_score": liveness_risk, "face_similarity": face_similarity, "face_verdict": face_verdict,
        "face_risk": face_risk, "biometric_score": biometric_score, "total_risk": total,
        "risk_decision": risk_decision, "decision": decision,
        "reasons": ordered_reasons + policy_reasons,
        "policy_reasons": policy_reasons, "validation_errors": errors, "evidence_json": evidence,
        "processing_ms": 0.0,
    })
    # Ground truth is appended after all inference and policy decisions are complete.
    if isinstance(raw, dict) and event["source"] in {"replay", "demo"}:
        for field in ("attack_type", "attack_variant"):
            value = raw.get(field)
            event[field] = str(value)[:config.MAX_FIELD_LENGTH] if value is not None else None
        # Demo purpose is presentation metadata, not a detector input or a new
        # schema field. Keeping it inside the existing evidence object avoids
        # changing the frozen attempts row shape.
        if event["source"] == "demo" and raw.get("scenario_label") is not None:
            evidence["scenario_label"] = str(raw.get("scenario_label"))[:config.MAX_FIELD_LENGTH]
            event["evidence_json"] = evidence
    with conn:
        insert_attempt(conn, event, commit=False)
    # Include the first durable SQLite commit in end-to-end processing latency.
    # Updating the latency field itself is audit bookkeeping outside this measurement.
    event["processing_ms"] = round((time.perf_counter() - started) * 1000, 3)
    with conn:
        conn.execute("UPDATE attempts SET processing_ms=? WHERE attempt_id=?", (event["processing_ms"], event["attempt_id"]))
    event["evidence"] = evidence
    return event
