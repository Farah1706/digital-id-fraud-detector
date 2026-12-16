from db.database import connect
from pipeline import normalize_event, process_attempt


def _event(**labels):
    event = {
        "attempt_id": "label-isolation",
        "timestamp": "2026-09-10T10:00:00",
        "user_id": "USER-A", "username": "user_a", "ip_address": "192.0.2.90", "device_id": "DEVICE-A",
        "login_success": True, "document_id": "DOC-A", "dob": "1995-01-15", "declared_age": 31,
        "issue_date": "2024-01-01", "expiry_date": "2030-01-01", "phone": "PHONE-A",
        "nationality": "FICTIONAL", "emirate": "Dubai", "liveness_state": "PASS", "face_required": False,
        "source": "replay", "history_scope": "label-isolation", "run_id": "label-isolation",
    }
    event.update(labels)
    return event


def test_ground_truth_labels_are_not_detector_inputs():
    first, errors = normalize_event(_event(attack_type="legitimate", attack_variant="NORMAL"))
    second, second_errors = normalize_event(_event(attack_type="forged", attack_variant="HARD"))
    assert not errors and not second_errors
    assert "attack_type" not in first and "attack_variant" not in first
    assert "attack_type" not in second and "attack_variant" not in second
    conn_a, conn_b = connect(":memory:"), connect(":memory:")
    try:
        left = process_attempt(_event(attack_type="legitimate", attack_variant="NORMAL"), conn_a)
        right = process_attempt(_event(attack_type="forged", attack_variant="HARD"), conn_b)
    finally:
        conn_a.close(); conn_b.close()
    for field in ("credential_score", "synthetic_score", "document_score", "biometric_score", "total_risk", "risk_decision", "decision"):
        assert left[field] == right[field]
