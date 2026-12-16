import io
import json
import math

import pytest
from PIL import Image

import config
from detectors import face_verification as face


def image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (320, 320), "white").save(buffer, "PNG")
    return buffer.getvalue()


class FakeDetector:
    def __init__(self, count=1):
        self.count = count

    def detect(self, image):
        import numpy as np

        return (np.array([[20, 20, 180, 180]] * self.count), [0.99] * self.count) if self.count else (None, None)

    def extract(self, image, boxes, save_path):
        import torch

        assert save_path is None
        return torch.zeros((1, 3, 160, 160))


def fake_models(monkeypatch, similarity=0.8, face_count=1):
    import torch

    monkeypatch.setattr(face, "_load_models", lambda signature: (FakeDetector(face_count), lambda inputs: torch.tensor([[1.0, 0.0], [similarity, math.sqrt(1 - similarity ** 2)]]), None))


def test_face_missing_or_corrupt_never_adds_fraud_risk():
    for document, selfie in [(None, None), (image_bytes(), None), (b"bad", image_bytes())]:
        result = face.verify(document, selfie)
        assert result["verdict"] == "UNAVAILABLE" and result["risk"] == 0 and result["similarity"] is None


def test_face_missing_weights_is_offline_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FACENET_WEIGHTS_PATH", tmp_path / "missing.pt")
    result = face.verify(image_bytes(), image_bytes())
    assert result["verdict"] == "UNAVAILABLE" and result["risk"] == 0
    assert face.model_status()["status"] == "Unavailable"


def test_corrupt_weights_fail_without_crashing(monkeypatch, tmp_path):
    path = tmp_path / "corrupt.pt"
    path.write_bytes(b"not a torch checkpoint")
    monkeypatch.setattr(config, "FACENET_WEIGHTS_PATH", path)
    result = face.verify(image_bytes(), image_bytes())
    assert result["verdict"] == "UNAVAILABLE" and result["risk"] == 0
    assert face.model_status()["status"] == "Unavailable"


@pytest.mark.parametrize("count", [0, 2])
def test_no_face_or_ambiguous_faces_are_completeness(monkeypatch, count):
    fake_models(monkeypatch, face_count=count)
    result = face.verify(image_bytes(), image_bytes())
    assert result["verdict"] == "UNAVAILABLE" and result["risk"] == 0


@pytest.mark.parametrize("similarity,verdict,risk", [(0.8, "MATCH", 0), (0.6, "UNCERTAIN", 45), (0.2, "MISMATCH", 85)])
def test_cosine_thresholds_and_serializable_nonbiometric_evidence(monkeypatch, similarity, verdict, risk):
    fake_models(monkeypatch, similarity=similarity)
    result = face.verify(image_bytes(), image_bytes())
    assert result["verdict"] == verdict and result["risk"] == risk
    assert result["similarity"] == pytest.approx(similarity)
    encoded = json.dumps(result)
    assert all(term not in encoded for term in ("embedding", "crop", "landmark", "npy", "face_db"))


def test_actual_cached_mtcnn_finds_no_face_in_blank_images():
    if not config.FACENET_WEIGHTS_PATH.is_file():
        pytest.skip("Optional FaceNet weights not pre-cached; offline fallback tested separately")
    result = face.verify(image_bytes(), image_bytes())
    assert result["verdict"] == "UNAVAILABLE" and result["risk"] == 0
    assert result["evidence"]["document_usable_faces"] == 0
    assert face.model_status()["status"] == "Ready"


def test_actual_embedding_cosine_arithmetic_smoke_only(monkeypatch):
    """Synthetic tensors bypass detection; not a portrait calibration experiment."""
    if not config.FACENET_WEIGHTS_PATH.is_file():
        pytest.skip("Optional FaceNet weights not pre-cached")
    import torch

    synthetic_tensor = torch.rand((3, 160, 160), generator=torch.Generator().manual_seed(config.BIOMETRIC_SANITY_SEED)) * 2 - 1
    monkeypatch.setattr(face, "_one_face", lambda detector, image, role: (synthetic_tensor, None, 1))
    result = face.verify(image_bytes(), image_bytes())
    assert result["similarity"] == pytest.approx(1.0, abs=1e-5)
    assert result["verdict"] == "MATCH"
