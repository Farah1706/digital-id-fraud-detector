"""Document portrait versus selfie matching, separate from simulated liveness.

MTCNN crops and FaceNet embeddings are transient local variables only. Public
results contain similarity, verdict and non-biometric availability explanations.
Runtime never downloads weights; run ``python -m model.precache_facenet`` first.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import RLock

import config
from detectors.document_fraud import decode_image

_LOCK = RLock()
_LAST_LOAD_ERROR = ""
_LAST_LOAD_SIGNATURE = None
_LOADED_SIGNATURE = None


def _weights_path() -> Path:
    return Path(getattr(config, "FACENET_WEIGHTS_PATH", config.TORCH_HOME / "checkpoints" / "20180402-114759-vggface2.pt"))


def _signature() -> tuple[str, int, int]:
    path = _weights_path()
    try:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size
    except OSError:
        return str(path), 0, 0


def model_status() -> dict:
    """Inspect cache without importing/loading a neural network at app startup."""
    signature = _signature()
    ready = bool(signature[2]) and _LOADED_SIGNATURE == signature
    error = _LAST_LOAD_ERROR if _LAST_LOAD_SIGNATURE == signature else ""
    reason = "MTCNN and VGGFace2 loaded successfully; local inference ready" if ready else (error or "Weights are bundled locally; the network loads on the first verification")
    if not signature[2]:
        reason = "VGGFace2 weights unavailable; run python -m model.precache_facenet while online"
    # "Standby" is the ordinary state of a lazily loaded network whose weights
    # are present. Reporting it as degraded would suggest an impairment that
    # does not exist; a load that actually failed still reports Unavailable.
    if ready:
        status = "Ready"
    elif signature[2]:
        status = "Unavailable" if error else "Standby"
    else:
        status = "Unavailable"
    return {"status": status, "ready": ready, "reason": reason,
            "checkpoint": signature[0], "threshold": config.FACE_MATCH_THRESHOLD,
            "review_threshold": config.FACE_REVIEW_THRESHOLD, "provisional": True,
            "loaded": ready}


@lru_cache(maxsize=1)
def _load_models(signature: tuple[str, int, int]):
    global _LAST_LOAD_ERROR, _LAST_LOAD_SIGNATURE, _LOADED_SIGNATURE
    if not signature[2]:
        return None, None, "FaceNet weights are not cached locally"
    try:
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN

        torch.set_num_threads(config.TORCH_NUM_THREADS)
        state = torch.load(signature[0], map_location="cpu", weights_only=True)
        resnet = InceptionResnetV1(pretrained=None, classify=True, num_classes=8631)
        resnet.load_state_dict(state, strict=True)
        resnet.classify = False
        resnet.eval()
        detector = MTCNN(image_size=config.FACE_IMAGE_SIZE, margin=config.FACE_MARGIN,
                         min_face_size=config.FACE_MIN_SIZE, thresholds=list(config.FACE_DETECTION_THRESHOLDS),
                         keep_all=True, device="cpu", post_process=True)
        detector.eval()
        _LAST_LOAD_ERROR = ""
        _LAST_LOAD_SIGNATURE = signature
        _LOADED_SIGNATURE = signature
        return detector, resnet, None
    except Exception as exc:
        _LAST_LOAD_ERROR = f"FaceNet could not load ({type(exc).__name__}: {exc})"
        _LAST_LOAD_SIGNATURE = signature
        _LOADED_SIGNATURE = None
        return None, None, _LAST_LOAD_ERROR


def _unavailable(reason: str, **details) -> dict:
    return {"similarity": None, "verdict": "UNAVAILABLE", "risk": 0.0,
            "reasons": [f"Face verification unavailable — manual or additional verification required: {reason}"],
            "evidence": {"available": False, "status": "Unavailable", "reason": reason,
                         "threshold_provisional": True, "threshold": config.FACE_MATCH_THRESHOLD,
                         "review_threshold": config.FACE_REVIEW_THRESHOLD, **details}}


def _one_face(detector, image, role):
    """Select a confident primary document portrait; reject ambiguous faces."""
    import numpy as np

    image.thumbnail((config.FACE_MAX_INPUT_DIMENSION, config.FACE_MAX_INPUT_DIMENSION))
    boxes, probabilities = detector.detect(image)
    if boxes is None:
        return None, f"No usable face detected in {role}", 0
    usable = [i for i, (box, probability) in enumerate(zip(boxes, probabilities))
              if probability is not None and np.isfinite(float(probability))
              and float(probability) >= config.FACE_MIN_DETECTION_PROBABILITY
              and min(float(box[2] - box[0]), float(box[3] - box[1])) >= config.FACE_MIN_SIZE]
    detected_count = len(usable)
    if role == 'document' and len(usable) > 1:
        ranked = sorted(usable, key=lambda i: (boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1]), reverse=True)
        areas = [(boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1]) for i in ranked]
        if areas[0] >= config.FACE_DOCUMENT_PRIMARY_AREA_RATIO * areas[1]:
            usable = ranked[:1]
    if len(usable) != 1:
        return None, f"{len(usable)} usable faces detected in {role}; exactly one is required", len(usable)
    # Explicit save_path=None: never persist a face crop.
    faces = detector.extract(image, np.asarray(boxes)[[usable[0]]], save_path=None)
    if faces is None:
        return None, f"Face extraction unavailable for {role}", 0
    return faces[0] if faces.ndim == 4 else faces, None, detected_count


def verify(document_bytes: bytes | None = None, selfie_bytes: bytes | None = None) -> dict:
    """Return cosine similarity and provisional verdict; UNAVAILABLE risk is 0."""
    if not document_bytes or not selfie_bytes:
        return _unavailable("Both a readable document portrait and a selfie are required")
    document, _, document_error = decode_image(document_bytes)
    selfie, _, selfie_error = decode_image(selfie_bytes)
    if document is None or selfie is None:
        return _unavailable(f"Document: {document_error or 'readable'}; selfie: {selfie_error or 'readable'}")
    detector, resnet, load_error = _load_models(_signature())
    if load_error:
        return _unavailable(load_error)
    try:
        import torch

        with _LOCK, torch.inference_mode():
            doc_face, doc_error, doc_count = _one_face(detector, document, "document")
            selfie_face, selfie_error, selfie_count = _one_face(detector, selfie, "selfie")
            details = {"document_usable_faces": doc_count, "selfie_usable_faces": selfie_count}
            if doc_error or selfie_error:
                return _unavailable("; ".join(error for error in (doc_error, selfie_error) if error), **details)
            embeddings = resnet(torch.stack([doc_face, selfie_face]))
            similarity = float(torch.nn.functional.cosine_similarity(embeddings[0:1], embeddings[1:2], dim=1).item())
            if not torch.isfinite(torch.tensor(similarity)):
                return _unavailable("FaceNet returned a non-finite similarity", **details)
            similarity = max(-1.0, min(1.0, similarity))
        if similarity >= config.FACE_MATCH_THRESHOLD:
            verdict, risk = "MATCH", 0.0
        elif similarity >= config.FACE_REVIEW_THRESHOLD:
            verdict, risk = "UNCERTAIN", float(config.FACE_UNCERTAIN_RISK)
        else:
            verdict, risk = "MISMATCH", float(config.FACE_MISMATCH_RISK)
        return {"similarity": round(similarity, 6), "verdict": verdict, "risk": risk,
                "reasons": [f"Face cosine similarity {similarity:.3f}: {verdict}; provisional match threshold {config.FACE_MATCH_THRESHOLD:.2f}, review threshold {config.FACE_REVIEW_THRESHOLD:.2f}"],
                "evidence": {"available": True, "status": "Ready", "threshold_provisional": True,
                             "threshold": config.FACE_MATCH_THRESHOLD, "review_threshold": config.FACE_REVIEW_THRESHOLD,
                             "method": "MTCNN + VGGFace2 InceptionResnetV1 cosine similarity",
                             "liveness": "Separate, explicitly simulated", **details}}
    except Exception as exc:
        return _unavailable(f"Face inference failed safely ({type(exc).__name__}: {exc})")


def detect(event: dict, conn=None):
    result = verify(event.get("document_bytes"), event.get("selfie_bytes"))
    return result["risk"], result["reasons"], result["evidence"]
