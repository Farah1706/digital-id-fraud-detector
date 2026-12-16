import io
import json

import pytest


@pytest.fixture(autouse=True)
def isolate_policy_tests_from_optional_document_weights(monkeypatch, tmp_path):
    # These tests assert fusion/privacy policy, not research CNN predictions on
    # their drawn PNG fixture. Actual model + FaceNet replay is tested separately.
    import config
    monkeypatch.setattr(config, 'DOCUMENT_MODEL_PATH', tmp_path / 'no_document_weights.pt')
from PIL import Image

import config
import pipeline
from db.database import connect, get_attempt, list_attempts


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def document():
    image = Image.new("RGB", (600, 380), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def event(**changes):
    result = dict(attempt_id="current", timestamp="2026-09-08T12:00:00", user_id="user-one", username="one",
                  ip_address="203.0.113.1", device_id="DEV-one", login_success=True,
                  dob="1996-01-01", declared_age=30, issue_date="2021-01-01", expiry_date="2031-01-01",
                  phone="+971500000001", liveness_state="PASS")
    result.update(changes)
    return result


def unavailable(*args):
    return dict(similarity=None, verdict="UNAVAILABLE", risk=0, reasons=["No usable faces"], evidence={"available": False})


def test_missing_face_is_zero_fraud_but_step_up(conn, document, monkeypatch):
    monkeypatch.setattr(pipeline.face_verification, "verify", unavailable)
    result = pipeline.process_attempt(event(), conn, document, "document.png")
    assert result["face_risk"] == 0
    assert result["biometric_score"] == 0
    assert result["risk_decision"] == "ALLOW"
    assert result["decision"] == "STEP-UP"
    assert result["policy_reasons"] == ["Face verification unavailable — manual or additional verification required"]
    assert result["document_sha256"] and result["document_phash"]
    assert result["processing_ms"] > 0
    assert get_attempt(conn, result["attempt_id"])["processing_ms"] == result["processing_ms"]


def test_matched_face_can_allow_and_embeddings_never_persist(conn, document, monkeypatch):
    monkeypatch.setattr(pipeline.face_verification, "verify", lambda *args: {
        "similarity": 0.92, "verdict": "MATCH", "risk": 0, "reasons": ["Cosine similarity 0.92"],
        "embedding": [0.2, 0.7], "evidence": {"available": True, "embedding": [0.3], "face_crop": "private"},
    })
    result = pipeline.process_attempt(event(), conn, document, "document.png", b"selfie")
    assert result["decision"] == "ALLOW"
    assert result["face_similarity"] == 0.92
    stored = json.dumps(get_attempt(conn, result["attempt_id"]))
    assert "embedding" not in stored
    assert "face_crop" not in stored
    assert "private" not in stored
    assert "selfie" not in {row[1] for row in conn.execute("PRAGMA table_info(attempts)")}


def test_biometric_fusion_uses_max_and_unavailable_forces_zero_risk(conn, document, monkeypatch):
    monkeypatch.setattr(pipeline.face_verification, "verify", lambda *args: {
        "similarity": 0.1, "verdict": "MISMATCH", "risk": 85, "reasons": [], "evidence": {"available": True},
    })
    result = pipeline.process_attempt(event(liveness_state="UNCERTAIN"), conn, document, "document.png")
    assert result["biometric_score"] == 85  # Not 85 + 45 and not two correlation modules.
    assert result["total_risk"] == 85
    assert result["decision"] == "BLOCK"
    monkeypatch.setattr(pipeline.face_verification, "verify", lambda *args: {
        "similarity": None, "verdict": "UNAVAILABLE", "risk": 100, "reasons": [], "evidence": {},
    })
    result = pipeline.process_attempt(event(), conn, document, "document.png")
    assert result["face_risk"] == 0


def test_truth_and_supplied_risk_hashes_never_enter_detectors(conn, document, monkeypatch):
    observed = []
    for module in (pipeline.credential_stuffing, pipeline.synthetic_identity, pipeline.liveness):
        original = module.detect
        def wrapped(value, database, original=original):
            observed.append(dict(value))
            assert "attack_type" not in value and "attack_variant" not in value
            assert "credential_score" not in value and "total_risk" not in value
            assert value.get("document_sha256") != "forged-input-hash"
            return original(value, database)
        monkeypatch.setattr(module, "detect", wrapped)
    monkeypatch.setattr(pipeline.face_verification, "verify", unavailable)
    result = pipeline.process_attempt(event(source="replay", history_scope="run-one", face_required=False,
        attack_type="forged", attack_variant="HARD", credential_score=100, total_risk=100,
        document_sha256="forged-input-hash"), conn, document, "document.png")
    assert len(observed) == 3
    assert result["attack_type"] == "forged"
    assert result["credential_score"] == 0
    assert result["decision"] == "ALLOW"


@pytest.mark.parametrize("raw", [None, [], "bad", {}, {"declared_age": float("nan"), "dob": "bad", "ip_address": "bad"}])
def test_malformed_attempts_persist_without_crashing(conn, raw, monkeypatch):
    monkeypatch.setattr(pipeline.face_verification, "verify", unavailable)
    result = pipeline.process_attempt(raw, conn, b"not an image", "broken.png")
    assert result["validation_errors"]
    assert result["decision"] != "ALLOW"
    assert result["document_score"] == 0
    assert get_attempt(conn, result["attempt_id"])


def test_duplicate_attempt_ids_are_renewed(conn, document, monkeypatch):
    monkeypatch.setattr(pipeline.face_verification, "verify", unavailable)
    first = pipeline.process_attempt(event(), conn, document, "document.png")
    second = pipeline.process_attempt(event(), conn, document, "document.png")
    assert first["attempt_id"] != second["attempt_id"]
    assert len(list_attempts(conn)) == 2


def test_strongest_module_explanation_is_first(conn, document, monkeypatch):
    monkeypatch.setattr(pipeline.face_verification, "verify", unavailable)
    pipeline.process_attempt(event(attempt_id="first", user_id="different-user"), conn, document, "document.png")
    result = pipeline.process_attempt(event(), conn, document, "document.png")
    assert result["credential_score"] == 0
    assert result["synthetic_score"] == 90
    assert result["decision"] == "BLOCK"
    assert result["reasons"][0].startswith("Exact document SHA-256 reused")


def test_interactive_cannot_disable_face_or_reset_scope(conn, document, monkeypatch):
    monkeypatch.setattr(pipeline.face_verification, "verify", unavailable)
    result = pipeline.process_attempt(event(face_required=False, history_scope="new", run_id="new"), conn, document, "doc.png")
    assert result["face_required"] is config.FACE_REQUIRED
    assert result["history_scope"] == "interactive"
    assert result["run_id"] is None
    assert result["decision"] == "STEP-UP"


def test_timestamp_normalized_to_utc_and_phone_normalized():
    result, errors = pipeline.normalize_event(event(timestamp="2026-09-08T16:00:00+04:00", phone="+971 (50) 000-0001"))
    assert result["timestamp"] == "2026-09-08T12:00:00"
    assert result["phone"] == "+971500000001"
    assert errors == []


def test_external_document_path_never_read(conn, monkeypatch):
    monkeypatch.setattr(pipeline.face_verification, "verify", unavailable)
    result = pipeline.process_attempt(event(document_path="../../unrelated.txt"), conn)
    assert result["document_path"] is None
    assert any("inside this project's data folder" in error for error in result["validation_errors"])


def test_demo_scenario_label_is_evidence_metadata_without_changing_frozen_schema(conn, document, monkeypatch):
    monkeypatch.setattr(pipeline.face_verification, "verify", unavailable)
    result = pipeline.process_attempt(
        event(source="demo", history_scope="scenario-check", scenario_label="Clean legitimate user"),
        conn, document, "document.png")
    stored = get_attempt(conn, result["attempt_id"])
    assert stored["evidence"]["scenario_label"] == "Clean legitimate user"
    assert "scenario_label" not in {row[1] for row in conn.execute("PRAGMA table_info(attempts)")}
