"""Identity consistency and cross-record reuse. No demographic risk features."""
from __future__ import annotations

from datetime import date, datetime

import config
from db.database import document_hash_history, identity_count, matching_history


def _date(value) -> date | None:
    try:
        return date.fromisoformat(str(value)) if value else None
    except (ValueError, TypeError):
        return None


def detect(event: dict, conn) -> tuple[float, list[str], dict]:
    today = datetime.fromisoformat(event["timestamp"]).date()
    dob, issue, expiry = (_date(event.get(key)) for key in ("dob", "issue_date", "expiry_date"))
    score, reasons = 0.0, []
    evidence = {"as_of_date": today.isoformat(), "derived_age": None,
                "declared_age": event.get("declared_age"), "date_issues": [],
                "phone_identity_count": 0, "device_identity_count": 0,
                "exact_document_matches": [], "near_document_matches": []}
    if dob:
        derived_age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        evidence["derived_age"] = derived_age
        if event.get("declared_age") is not None:
            try:
                declared_age = int(event["declared_age"])
                if abs(derived_age - declared_age) > config.AGE_DISCREPANCY_TOLERANCE_YEARS:
                    score += config.SYN_POINTS_AGE_DOB
                    reasons.append(f"Declared age {declared_age} differs from DOB-derived age {derived_age} as of {today.isoformat()}")
            except (ValueError, TypeError):
                pass
    issues = evidence["date_issues"]
    if dob and dob > today:
        issues.append(f"DOB {dob} is after attempt date {today}")
    if issue and expiry and expiry < issue:
        issues.append(f"expiry {expiry} precedes issue {issue}")
    if issue and issue > today:
        issues.append(f"issue {issue} is after attempt date {today}")
    if expiry and (today - expiry).days > config.EXPIRY_GRACE_DAYS:
        issues.append(f"document expired on {expiry}, before attempt date {today}")
    if issue and dob and issue < dob:
        issues.append(f"issue {issue} precedes DOB {dob}")
    if issues:
        score += config.SYN_POINTS_IMPOSSIBLE_DATES
        reasons.append("Document date inconsistency: " + "; ".join(issues))
    for field, threshold, points in (
        ("phone", config.PHONE_IDENTITY_THRESHOLD, config.SYN_POINTS_PHONE_REUSE),
        ("device_id", config.DEVICE_IDENTITY_THRESHOLD, config.SYN_POINTS_DEVICE_REUSE),
    ):
        count = identity_count(conn, event, field)
        evidence["phone_identity_count" if field == "phone" else "device_identity_count"] = count
        if count > threshold:
            score += points
            label = "Phone" if field == "phone" else "Device"
            reasons.append(f"{label} {event.get(field)} is linked to {count} distinct user IDs (threshold > {threshold})")
    if event.get("user_id") and event.get("document_sha256"):
        matches = [row for row in matching_history(conn, event, "document_sha256")
                   if row.get("user_id") and row["user_id"] != event["user_id"]]
        evidence["exact_document_matches"] = [
            {"attempt_id": row["attempt_id"], "user_id": row["user_id"], "timestamp": row["timestamp"]}
            for row in matches[:config.TIMELINE_LIMIT]
        ]
        if matches:
            count = len({row["user_id"] for row in matches})
            score = max(score, config.EXACT_DOCUMENT_REUSE_FLOOR)
            reasons.insert(0, f"Exact document SHA-256 reused by {count} other user ID(s); identity/document reuse, not proof of forgery")
    if (config.PHASH_REUSE_ENABLED and event.get("user_id") and event.get("document_phash")
            and not evidence["exact_document_matches"]):
        current = str(event["document_phash"])
        for row in document_hash_history(conn, event):
            previous = str(row["document_phash"])
            if len(previous) != len(current):
                continue
            try:
                distance = (int(current, 16) ^ int(previous, 16)).bit_count()
            except ValueError:
                continue
            if distance <= config.PHASH_MAX_DISTANCE:
                detail, prior_detail = event.get('document_detail_hash'), row.get('document_detail_hash')
                if detail and prior_detail:
                    try:
                        detail_distance = (int(detail, 16) ^ int(prior_detail, 16)).bit_count()
                    except (TypeError, ValueError):
                        detail_distance = None
                    if detail_distance is not None and detail_distance > config.DOCUMENT_DETAIL_HASH_MAX_DISTANCE:
                        # Shared document layout alone is insufficient for reuse.
                        continue
                evidence["near_document_matches"].append({
                    "attempt_id": row["attempt_id"], "user_id": row["user_id"],
                    "timestamp": row["timestamp"], "phash_distance": distance,
                })
                if len(evidence["near_document_matches"]) >= config.TIMELINE_LIMIT:
                    break
        if evidence["near_document_matches"]:
            minimum = min(row["phash_distance"] for row in evidence["near_document_matches"])
            score = max(score, config.NEAR_DOCUMENT_REUSE_FLOOR)
            reasons.insert(0, f"Visually similar document under another user ID: minimum pHash distance {minimum} <= provisional threshold {config.PHASH_MAX_DISTANCE}; review identity reuse")
    if not reasons:
        reasons.append(f"No identity consistency or reuse threshold exceeded; phone linked to {evidence['phone_identity_count']} and device to {evidence['device_identity_count']} distinct user IDs")
    return min(100.0, score), reasons, evidence
