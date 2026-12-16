"""Cross-module regression tests for availability, privacy and concurrent history."""
import io
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from PIL import Image

import config
import pipeline
from db.database import connect, list_attempts


def event(**changes):
    result = dict(timestamp="2026-09-08T12:00:00", user_id="fictional-one", username="fictional-one",
                  ip_address="203.0.113.10", device_id="TEST-DEVICE", login_success=True,
                  dob="1996-01-01", declared_age=30, issue_date="2021-01-01", expiry_date="2031-01-01",
                  phone="+971500000001", liveness_state="PASS", source="demo", face_required=False)
    result.update(changes)
    return result


def picture():
    buffer = io.BytesIO()
    Image.new("RGB", (600, 400), "navy").save(buffer, "PNG")
    return buffer.getvalue()


def test_missing_model_end_to_end_has_no_fake_cnn_probability(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "absent.pt")
    monkeypatch.setattr(config, "FACENET_WEIGHTS_PATH", tmp_path / "absent-face.pt")
    conn = connect(":memory:")
    result = pipeline.process_attempt(event(face_required=True), conn, picture(), "synthetic.png", picture())
    assert result["evidence"]["document"]["model_status"] == "Degraded"
    assert result["evidence"]["document"]["cnn_probability"] is None
    assert result["document_score"] <= 5
    assert result["face_verdict"] == "UNAVAILABLE"
    assert result["face_risk"] == 0
    assert result["risk_decision"] == "ALLOW"
    assert result["decision"] == "STEP-UP"
    conn.close()


def test_ground_truth_changes_neither_scores_nor_decision(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "absent.pt")
    results = []
    for attack_type, attack_variant in (("legitimate", "NONE"), ("forged", "HARD")):
        conn = connect(":memory:")
        result = pipeline.process_attempt(event(attack_type=attack_type, attack_variant=attack_variant), conn, picture(), "synthetic.png")
        results.append({key: result[key] for key in ("credential_score", "synthetic_score", "document_score", "biometric_score", "total_risk", "decision", "reasons")})
        conn.close()
    assert results[0] == results[1]


def test_minimum_iso_timestamp_does_not_overflow_history():
    conn = connect(":memory:")
    result = pipeline.process_attempt(event(timestamp="0001-01-01T00:00:00"), conn)
    assert result["timestamp"] == "0001-01-01T00:00:00"
    assert result["decision"] in {"STEP-UP", "BLOCK"}
    conn.close()


def test_concurrent_sessions_score_atomic_history(tmp_path):
    path = tmp_path / "concurrent.db"
    conn = connect(path)
    conn.close()
    barrier = Barrier(12)

    def run(index):
        database = connect(path)
        barrier.wait(timeout=15)
        try:
            return pipeline.process_attempt(event(attempt_id=f"concurrent-{index}", user_id=f"user-{index}",
                username=f"user-{index}", login_success=False, phone=None), database)
        finally:
            database.close()

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(run, range(12)))
    assert sorted(result["evidence"]["credential"]["ip_attempts"] for result in results) == list(range(1, 13))
    assert max(result["credential_score"] for result in results) == 90
    conn = connect(path)
    assert len(list_attempts(conn)) == 12
    conn.close()
