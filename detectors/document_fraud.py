"""Image checks and optional document classifier; file bytes stay in memory.

Identity reuse is deliberately absent here: hashes are returned for the separate
cross-record detector. Absence/corruption is a completeness concern, not proof of
forgery. No CNN probability is manufactured when a checkpoint is unavailable.
"""
from __future__ import annotations

import hashlib
import io
import warnings
from functools import lru_cache
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

import config

_EXTENSIONS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP", ".tif": "TIFF", ".tiff": "TIFF", ".bmp": "BMP"}
_EDITORS = ("photoshop", "gimp", "paint.net", "affinity", "pixelmator", "adobe", "imagemagick")


def _checkpoint_signature() -> tuple[str, int, int]:
    path = Path(config.DOCUMENT_MODEL_PATH)
    try:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size
    except OSError:
        return str(path), 0, 0


@lru_cache(maxsize=2)
def _load_document_model(signature: tuple[str, int, int]):
    """Lazy, local-only inference. weights_only avoids unpickling model objects."""
    if not signature[2]:
        return None, "Document ML unavailable — degraded metadata-only mode (checkpoint missing)"
    try:
        import torch
        from torchvision.models import resnet18

        torch.set_num_threads(config.TORCH_NUM_THREADS)
        checkpoint = torch.load(signature[0], map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("architecture") != "resnet18":
            raise ValueError("Expected a resnet18 checkpoint produced by model/train_resnet.py")
        if checkpoint.get("class_to_idx") != {"bona_fide": 0, "forged": 1}:
            raise ValueError("Checkpoint class mapping must be bona_fide=0, forged=1")
        if checkpoint.get('quality_approved') is False:
            raise ValueError('Checkpoint failed validation quality gate; collapsed or unvalidated model quarantined')
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.input_size = int(checkpoint.get('input_size', 224))
        model.input_sampling = checkpoint.get('input_sampling', 'whole_image')
        model.research_limitation = checkpoint.get('limitations', 'Synthetic research model; no Emirates ID validation')
        if model.input_sampling not in ('whole_image', 'native_grid_9'):
            raise ValueError('Unsupported document input sampling')
        if checkpoint.get('normalization', 'ImageNet') != 'ImageNet':
            raise ValueError('Unsupported normalization')
        model.eval()
        return model, "Local ResNet-18 checkpoint loaded"
    except Exception as exc:
        return None, f"Document ML unavailable — degraded metadata-only mode ({type(exc).__name__}: {exc})"


def model_status() -> dict:
    model, reason = _load_document_model(_checkpoint_signature())
    return {"status": "Ready" if model is not None else "Degraded", "ready": model is not None,
            "reason": reason, "checkpoint": str(config.DOCUMENT_MODEL_PATH),
            "scope": getattr(model, 'research_limitation', None),
            "input_sampling": getattr(model, 'input_sampling', None)}


def decode_image(content: bytes) -> tuple[Image.Image | None, dict, str | None]:
    """Decode a bounded image, rejecting bombs/multi-frame uploads safely.

    Returned Pillow image contains pixels only. Metadata is kept separately for
    document inspection. Used by face verification so both inputs get protection.
    """
    limit_bytes = getattr(config, "MAX_DOCUMENT_BYTES", config.MAX_UPLOAD_BYTES)
    limit_pixels = getattr(config, "MAX_DOCUMENT_PIXELS", config.DOCUMENT_MAX_PIXELS)
    if not isinstance(content, (bytes, bytearray)) or not content:
        return None, {}, "No document image supplied"
    if len(content) > limit_bytes:
        return None, {}, f"Image size {len(content):,} bytes exceeds the {limit_bytes:,}-byte upload limit"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as opened:
                width, height = opened.size
                if width * height > limit_pixels:
                    raise ValueError(f"Image has {width * height:,} pixels; limit is {limit_pixels:,}")
                if getattr(opened, "n_frames", 1) != 1:
                    raise ValueError("Multi-frame image uploads are not supported")
                if opened.format not in config.ALLOWED_DOCUMENT_FORMATS:
                    raise ValueError(f"Decoded format {opened.format} is unsupported")
                actual_format = opened.format
                info = {str(k): str(v)[:512] for k, v in opened.info.items() if k.lower() in ("software", "creator", "comment", "description")}
                exif = opened.getexif()
                software = str(exif.get(305, ""))[:512]
                has_metadata = bool(exif or info)
                opened.load()
                result = ImageOps.exif_transpose(opened).convert("RGB")
                result.info.clear()
        return result, {"decoded_format": actual_format, "width": width, "height": height,
                        "software_metadata": software or " ".join(info.values()), "has_metadata": has_metadata}, None
    except Exception as exc:
        return None, {}, f"Image could not be safely decoded ({type(exc).__name__}: {exc})"


def _encoding_variants(image: Image.Image):
    """Yield class-neutral encoding variants without writing user uploads.

    A PNG round trip is deliberately absent: it is lossless, so it reproduces the
    decoded pixels exactly and always returns the original probability. Measuring
    it again would cost a forward pass and would list a duplicate as if it were
    independent corroboration.
    """
    yield "original", image
    for quality in getattr(config, "DOCUMENT_CNN_TTA_QUALITIES", (95, 85, 70, 50)):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(quality), optimize=False)
        with Image.open(io.BytesIO(buffer.getvalue())) as reopened:
            yield f"jpeg-{int(quality)}", reopened.convert("RGB")
    resized = image.resize((max(1, int(image.width * 0.92)), max(1, int(image.height * 0.92))), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG", quality=88, optimize=False)
    with Image.open(io.BytesIO(buffer.getvalue())) as reopened:
        yield "resize-jpeg-88", reopened.convert("RGB")


def _predict_one(model, image: Image.Image) -> float:
    import torch
    from model.dataset import image_transform
    transform = image_transform(False, getattr(model, 'input_size', 224))
    if getattr(model, 'input_sampling', 'whole_image') == 'native_grid_9':
        from model.document_views import native_views, logits_for_images
        tensor = native_views(image, model.input_size).unsqueeze(0)
    else:
        from model.document_views import logits_for_images
        tensor = transform(image).unsqueeze(0)
    with torch.inference_mode():
        return float(torch.softmax(logits_for_images(model, tensor), dim=1)[0, 1].item())


def _predict_forged(image: Image.Image) -> tuple[float | None, str, list[dict]]:
    model, reason = _load_document_model(_checkpoint_signature())
    if model is None:
        return None, reason, []
    try:
        variants = []
        for label, variant in _encoding_variants(image):
            variants.append({"variant": label, "probability": round(_predict_one(model, variant), 6)})
        # A high score caused by one particular encoding is not enough evidence
        # to call a document forged.  The minimum is deliberately conservative.
        probability = min(item["probability"] for item in variants)
        return probability, reason, variants
    except Exception as exc:
        return None, f"Document inference unavailable ({type(exc).__name__}: {exc})", []


def inspect_document(document_bytes: bytes | None, document_name: str | None = None) -> dict:
    """Return score, content hashes, reasons and transparent image evidence."""
    image, metadata, error = decode_image(document_bytes)
    status = model_status()
    evidence = {"available": image is not None, "readable": image is not None,
                "model_status": status["status"], "model_reason": status["reason"],
                "model_scope": status.get('scope'),
                "metadata_score": 0.0, "cnn_probability": None, "signals": [], **metadata}
    if image is None:
        evidence["availability_reason"] = error
        return {"sha256": None, "phash": None, "score": 0.0, "reasons": [error], "evidence": evidence}

    score, reasons = 0.0, []
    extension = Path(str(document_name or "")).suffix.lower()
    actual = metadata["decoded_format"]
    if extension and _EXTENSIONS.get(extension) != actual:
        score += config.DOCUMENT_FORMAT_MISMATCH_POINTS
        reasons.append(f"Filename extension {extension} differs from decoded {actual} format")
        evidence["signals"].append("extension_format_mismatch")
    software = metadata["software_metadata"]
    if any(editor in software.lower() for editor in _EDITORS):
        score += config.DOCUMENT_EDITING_SOFTWARE_POINTS
        reasons.append(f"Editing-software metadata observed: {software}; editing alone does not establish forgery")
        evidence["signals"].append("editing_software_metadata")
    width, height = metadata["width"], metadata["height"]
    ratio = max(width, height) / max(1, min(width, height))
    if (min(width, height) < config.DOCUMENT_MIN_DIMENSION or max(width, height) > config.DOCUMENT_MAX_DIMENSION
            or ratio > getattr(config, "DOCUMENT_MAX_ASPECT_RATIO", 6.0)):
        score += config.DOCUMENT_DIMENSIONS_POINTS
        reasons.append(f"Image dimensions {width} × {height} pixels are implausible for a readable ID document")
        evidence["signals"].append("implausible_dimensions")
    if not metadata["has_metadata"]:
        score += config.DOCUMENT_MISSING_METADATA_POINTS
        reasons.append(f"No descriptive/EXIF metadata found; weak signal only (+{config.DOCUMENT_MISSING_METADATA_POINTS} points)")
        evidence["signals"].append("missing_metadata_weak")
    metadata_score = min(float(getattr(config, "DOCUMENT_METADATA_MAX", 65)), score)
    probability, model_reason, variants = _predict_forged(image)
    evidence.update(metadata_score=metadata_score, cnn_probability=probability,
                    cnn_probability_variants=variants,
                    model_status="Ready" if probability is not None else "Degraded", model_reason=model_reason)
    if probability is None:
        score = metadata_score
    else:
        score = config.DOCUMENT_CNN_WEIGHT * (100 * probability) + config.DOCUMENT_METADATA_WEIGHT * metadata_score
        reasons.insert(0, f"Document model forged probability {probability:.3f}; metadata score {metadata_score:.0f}/100")
        corroborating = metadata_score >= getattr(config, "DOCUMENT_CNN_CORROBORATION_MIN", 20.0) or bool(
            set(evidence["signals"]) & {"extension_format_mismatch", "editing_software_metadata", "implausible_dimensions"}
        )
        # An advisory CNN cannot cross the decision boundary on its own, even
        # if the configured cap is later raised. Independent metadata and the
        # other security modules retain their existing scoring and fusion.
        cap = min(float(config.DOCUMENT_CNN_STANDALONE_CAP), float(config.STEP_UP_MAX))
        evidence["cnn_corroborated"] = corroborating
        if not corroborating and score > cap:
            score = cap
            evidence["cnn_standalone_capped"] = True
            reasons.insert(0, f"CNN-only document signal capped at {cap:.0f}/100 pending corroborating evidence")
        else:
            evidence["cnn_standalone_capped"] = False
    if not reasons:
        reasons.append(f"Decoded {actual} image at {width} × {height} pixels; no configured metadata warnings")
    evidence["hash_note"] = "Standard pHash tolerates common resaving/resizing/compression; it is not claimed crop-resistant"
    evidence['detail_hash'] = str(imagehash.dhash(image, hash_size=16))
    return {"sha256": hashlib.sha256(document_bytes).hexdigest(), "phash": str(imagehash.phash(image)),
            "score": round(min(100.0, max(0.0, score)), 3), "reasons": reasons, "evidence": evidence}


def detect(event: dict, conn=None) -> tuple[float, list[str], dict]:
    result = inspect_document(event.get("document_bytes"), event.get("document_name"))
    return result["score"], result["reasons"], result["evidence"]
