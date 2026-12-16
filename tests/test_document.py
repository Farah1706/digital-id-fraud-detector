import io

from PIL import Image, ImageDraw, PngImagePlugin

import config
from detectors.document_fraud import inspect_document, model_status


def picture(size=(640, 400), format="PNG", metadata=None):
    image = Image.new("RGB", size, "navy")
    buffer = io.BytesIO()
    image.save(buffer, format=format, **(metadata or {}))
    return buffer.getvalue()


def test_valid_document_hashes_and_missing_exif_weak(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "missing.pt")
    result = inspect_document(picture(), "sample.png")
    assert len(result["sha256"]) == 64 and len(result["phash"]) == 16
    assert result["score"] <= 5
    assert result["evidence"]["available"] is True
    assert result["evidence"]["cnn_probability"] is None


def test_corrupt_and_missing_are_completeness_not_fraud():
    for data in (None, b"", b"this is not an image"):
        result = inspect_document(data, "x.png")
        assert result["score"] == 0
        assert result["evidence"]["available"] is False
        assert result["sha256"] is None and result["phash"] is None


def test_wrong_extension_and_metadata_warn(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "missing.pt")
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Software", "Adobe Photoshop")
    result = inspect_document(picture((40, 30), metadata={"pnginfo": metadata}), "claim.jpg")
    assert result["score"] == 60
    assert set(result["evidence"]["signals"]) == {"extension_format_mismatch", "editing_software_metadata", "implausible_dimensions"}


def test_document_reuse_does_not_change_forgery_score():
    data = picture()
    assert inspect_document(data, "a.png") == inspect_document(data, "a.png")


def test_missing_checkpoint_status(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "missing.pt")
    assert model_status()["status"] == "Degraded"


def test_image_limits_reject_without_decoding_large(monkeypatch):
    monkeypatch.setattr(config, "MAX_DOCUMENT_BYTES", 20, raising=False)
    result = inspect_document(picture(), "x.png")
    assert result["evidence"]["available"] is False
    assert "upload limit" in result["reasons"][0]


def test_multiframe_image_rejected():
    buffer = io.BytesIO()
    Image.new("RGB", (200, 200), "white").save(buffer, format="TIFF", save_all=True,
        append_images=[Image.new("RGB", (200, 200), "black")])
    result = inspect_document(buffer.getvalue(), "x.tif")
    assert result["score"] == 0 and result["sha256"] is None


def test_standard_phash_tolerates_resizing_and_jpeg_resave():
    import imagehash
    image = Image.new("RGB", (640, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 40, 200, 340), fill="navy")
    draw.ellipse((290, 70, 470, 230), fill="brown")
    draw.line((260, 320, 610, 280), width=12, fill="black")
    original, changed = io.BytesIO(), io.BytesIO()
    image.save(original, "PNG")
    image.resize((480, 300)).save(changed, "JPEG", quality=80)
    first = inspect_document(original.getvalue(), "document.png")
    second = inspect_document(changed.getvalue(), "document.jpg")
    assert first["sha256"] != second["sha256"]
    assert imagehash.hex_to_hash(first["phash"]) - imagehash.hex_to_hash(second["phash"]) <= config.PHASH_MAX_DISTANCE
