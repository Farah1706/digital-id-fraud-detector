"""Max-plus-correlation fusion, followed by separate verification-completeness policy."""
from __future__ import annotations

import math

import config


def _score(value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Module scores must be finite values in 0..100") from exc
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("Module scores must be finite values in 0..100")
    return value


def fuse(credential: float, synthetic: float, document: float, biometric: float) -> tuple[float, str]:
    # A strong independent signal must not be diluted by unrelated clean modules.
    scores = [_score(value) for value in (credential, synthetic, document, biometric)]
    suspicious = sum(score >= config.MODULE_SUSPICIOUS_THRESHOLD for score in scores)
    bonus = config.THREE_PLUS_MODULE_BONUS if suspicious >= 3 else config.TWO_MODULE_BONUS if suspicious == 2 else 0
    total = min(100.0, max(scores) + bonus)
    decision = "BLOCK" if total >= config.STEP_UP_MAX + 1 else "STEP-UP" if total >= config.ALLOW_MAX + 1 else "ALLOW"
    return total, decision


def apply_decision_policy(decision: str, *, face_required: bool = True,
                          face_verdict: str = "UNAVAILABLE", document_available: bool = True,
                          validation_errors: list[str] | None = None) -> tuple[str, list[str]]:
    """Missing verification adds operational controls, never invented fraud points."""
    if decision not in {"ALLOW", "STEP-UP", "BLOCK"}:
        raise ValueError("Unknown decision")
    reasons = []
    if face_required and face_verdict == "UNAVAILABLE":
        reasons.append("Face verification unavailable — manual or additional verification required")
    if not document_available:
        reasons.append("Document verification unavailable — provide a readable document or require manual verification")
    if validation_errors:
        reasons.append(f"Input verification incomplete: {len(validation_errors)} validation issue(s) require correction or manual review")
    return ("STEP-UP" if reasons and decision == "ALLOW" else decision), reasons
