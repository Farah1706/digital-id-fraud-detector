"""Advisory CNN policy through the same processing path as Verification."""
import io

import pytest
from PIL import Image, PngImagePlugin

import config
from db.database import connect
from detectors import document_fraud
from pipeline import process_attempt


def image_bytes(software=None):
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Description", "Fictional test image")
    if software:
        metadata.add_text("Software", software)
    stream = io.BytesIO()
    Image.new("RGB", (640, 400), "white").save(stream, "PNG", pnginfo=metadata)
    return stream.getvalue()


def event(**changes):
    values = dict(user_id="person-a", username="person_a", phone="PHONE-A",
                  ip_address="192.0.2.1", device_id="DEVICE-A", login_success=True,
                  dob="1995-01-15", declared_age=31, issue_date="2024-01-01",
                  expiry_date="2030-01-01", timestamp="2026-09-09T12:00:00",
                  liveness_state="PASS", source="demo", face_required=False)
    values.update(changes)
    return values


@pytest.fixture
def cnn(monkeypatch):
    monkeypatch.setattr(document_fraud, "model_status", lambda: {"status": "Ready", "reason": "Test CNN"})
    def set_probability(probability):
        monkeypatch.setattr(document_fraud, "_predict_forged",
                            lambda image: (probability, "Test CNN", []))
    set_probability(1.0)
    return set_probability


@pytest.mark.parametrize("cap", [55, 100])
@pytest.mark.parametrize("label", ["legitimate", "forged"])
def test_cnn_alone_cannot_block_even_if_cap_is_raised(cnn, monkeypatch, cap, label):
    monkeypatch.setattr(config, "DOCUMENT_CNN_STANDALONE_CAP", cap)
    conn = connect(":memory:")
    try:
        result = process_attempt(event(attack_type=label, attack_variant="CONTROL",
                                       research_control=True, suppress_near_document_reuse=True),
                                 conn, image_bytes(), "arbitrary-upload.png")
        assert result["decision"] == "STEP-UP"
        assert result["document_score"] <= config.STEP_UP_MAX
        assert result["credential_score"] == result["synthetic_score"] == result["biometric_score"] == 0
        assert result["evidence"]["document"]["cnn_corroborated"] is False
        assert "research_control" not in result and "suppress_near_document_reuse" not in result
    finally:
        conn.close()


def test_low_cnn_can_still_allow(cnn):
    cnn(0.05)
    conn = connect(":memory:")
    try:
        assert process_attempt(event(), conn, image_bytes(), "upload.png")["decision"] == "ALLOW"
    finally:
        conn.close()


def test_independent_editor_metadata_can_corroborate(cnn):
    conn = connect(":memory:")
    try:
        result = process_attempt(event(), conn, image_bytes("Adobe Photoshop"), "upload.png")
        assert result["decision"] == "BLOCK"
        assert result["evidence"]["document"]["cnn_corroborated"] is True
        assert result["evidence"]["document"]["metadata_score"] == config.DOCUMENT_EDITING_SOFTWARE_POINTS
    finally:
        conn.close()


def test_exact_reuse_remains_strong_evidence(cnn):
    conn = connect(":memory:")
    try:
        data = image_bytes()
        first = process_attempt(event(), conn, data, "upload.png")
        second = process_attempt(event(user_id="person-b", username="person_b"), conn, data, "renamed.png")
        assert first["decision"] == "STEP-UP"
        assert second["decision"] == "BLOCK"
        assert second["synthetic_score"] == config.EXACT_DOCUMENT_REUSE_FLOOR
    finally:
        conn.close()


def test_other_suspicious_modules_keep_fusion_behavior(cnn, monkeypatch):
    from detectors import credential_stuffing
    monkeypatch.setattr(credential_stuffing, "detect", lambda event, conn: (60, ["Independent campaign evidence"], {}))
    conn = connect(":memory:")
    try:
        result = process_attempt(event(), conn, image_bytes(), "upload.png")
        assert result["document_score"] == 55
        assert result["total_risk"] == 70
        assert result["decision"] == "BLOCK"
    finally:
        conn.close()
