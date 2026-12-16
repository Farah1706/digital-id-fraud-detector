"""Fictional local traffic; labels are evaluation ground truth, never detector inputs.

Generated documents are research illustrations, not identity documents or SIDTD.
They are never suitable for training/claiming document-classifier accuracy.
"""

from __future__ import annotations

import hashlib
import io
import random
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, PngImagePlugin

import config

ROOT = Path(__file__).resolve().parents[1]


def _seed_for(seed: int, name: str) -> int:
    return int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:16], 16)


def render_document(seed: int, base_id: str, *, tamper: str | None = None) -> bytes:
    """Make a visibly fictional image, with unique texture to avoid template pHash hits."""
    rng = random.Random(_seed_for(seed, base_id))
    image = Image.new("RGB", (480, 300), "white")
    draw = ImageDraw.Draw(image)
    # Strong, unique low-frequency structure prevents all mock documents having
    # nearly the same pHash merely because their decorative template is shared.
    for y in range(0, 300, 30):
        for x in range(0, 480, 40):
            value = rng.randint(25, 220)
            draw.rectangle((x, y, x + 39, y + 29), fill=(value, min(240, value + 20), min(250, value + 28)))
    draw.rectangle((8, 8, 471, 40), fill="#102739")
    draw.text((18, 18), "SYNTHETIC - NOT VALID", fill="white")
    draw.rectangle((160, 86, 461, 186), fill="#f2f5f6")
    draw.text((172, 98), "RESEARCH DEMO / FICTIONAL PERSON", fill="#102739")
    draw.text((172, 119), f"MOCK REF: {base_id[-25:]}", fill="#102739")
    draw.text((172, 140), "DOB: 1992-01-15", fill="#102739")
    draw.text((172, 161), "EXPIRY: 2030-01-01", fill="#102739")
    # A conspicuous geometric avatar, deliberately not a real face/photo.
    draw.rectangle((18, 76, 142, 213), fill="#c9d8df")
    draw.polygon(((80, 91), (115, 132), (80, 158), (45, 132)), fill="#607b8b")
    draw.rectangle((48, 170, 112, 195), fill="#607b8b")
    draw.text((28, 201), "MOCK AVATAR", fill="#102739")
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Description", "SYNTHETIC - NOT VALID; no citizen data")
    if tamper == "EASY":
        draw.rectangle((155, 102, 463, 151), fill="#f7d6be", outline="#a72d21", width=3)
        draw.text((172, 116), "REPLACED MOCK IDENTITY FIELD", fill="#761e18")
        metadata.add_text("Software", "Synthetic image editor")
    elif tamper == "HARD":
        draw.rectangle((217, 160, 300, 171), fill="#f2f5f6")
        draw.text((217, 161), "2038-09-01", fill="#102739")
    image_out = io.BytesIO()
    image.save(image_out, format="PNG", pnginfo=metadata)
    return image_out.getvalue()


def generate_traffic(
    split: str = "validation", run_id: str | None = None, *,
    face_required: bool = True, output_dir: str | Path | None = None, research_documents: bool = False, seed: int | None = None,
) -> list[dict]:
    """Return the chronological scenario: 160 legitimate and 75 attack events.

    With ``research_documents`` the fixture adapter attaches held-out SIDTD
    documents, synthetic portraits and 20 biometric-mismatch events, giving 255
    scored events. Without it the explicitly labelled illustration baseline of
    235 events is produced and carries no usable face evidence.

    Every replay has an independent history scope, so a second run cannot poison
    its counts. The optional face_required=False mode is an explicitly labelled
    non-biometric authentication baseline.
    """
    if split not in {"validation", "final-test"}:
        raise ValueError("split must be 'validation' or 'final-test'")
    seed = int(seed if seed is not None else (config.VALIDATION_SEED if split == 'validation' else config.TEST_SEED))
    rng = random.Random(seed)
    prefix = f"{split}-{seed}"
    scope = run_id or prefix
    generated_root = Path(output_dir) if output_dir is not None else ROOT / "data" / "generated"
    image_dir = generated_root / prefix
    image_dir.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 8 if split == "validation" else 9, 1, 9, 0, 0)
    events: list[dict] = []
    docs: dict[str, Path] = {}

    def document(key: str, tamper: str | None = None) -> Path:
        filename = f"{key}{'-' + tamper.lower() if tamper else ''}.png"
        path = image_dir / filename
        if key + str(tamper) not in docs:
            # The fixture cohort replaces every document, so illustration files
            # are only rendered for the explicitly labelled baseline.
            if not research_documents:
                path.write_bytes(render_document(seed, f"{prefix}-{key}", tamper=tamper))
            docs[key + str(tamper)] = path
        return path

    def event(index: str, second: int, attack: str = "legitimate", variant: str = "NORMAL", **changes) -> dict:
        row = {
            "attempt_id": f"{scope}-{index}", "run_id": scope,
            "history_scope": scope, "source": "replay", "split": split,
            "timestamp": (start + timedelta(seconds=second)).strftime("%Y-%m-%dT%H:%M:%S"),
            "user_id": f"{prefix}-person-{index}", "username": f"mock_user_{index}",
            "ip_address": f"198.51.100.{1 + rng.randrange(200)}",
            "device_id": f"{prefix}-device-{index}", "login_success": True,
            "document_id": f"MOCK-{prefix}-{index}", "document_path": None,
            "dob": "1992-01-15", "declared_age": 34,
            "issue_date": "2024-01-01", "expiry_date": "2030-01-01",
            "phone": f"MOCK-PHONE-{prefix}-{index}",
            "nationality": "FICTIONAL", "emirate": "Dubai",
            "liveness_state": "PASS", "liveness_score": 1.0,
            "face_required": face_required,
            "attack_type": attack, "attack_variant": variant,
        }
        row.update(changes)
        return row

    # 160 independent identities. A shared-IP office illustrates that low
    # volume NAT traffic alone is not evidence of an attack.
    for i in range(160):
        key = f"legit-{i:03}"
        events.append(event(key, i * 12 + rng.randrange(5), document_path=str(document(key)),
                            ip_address="192.0.2.25" if i % 12 == 0 else f"198.51.100.{i + 1}"))

    # 15 events / 28 seconds = about 32 attempts/min, with stable IP AND device.
    for i in range(15):
        key = f"stuff-e-{i:02}"
        events.append(event(key, 300 + i * 2, "stuffing", "EASY",
                            ip_address="203.0.113.7", device_id=f"{prefix}-stuff-e-device",
                            document_path=str(document(key)), login_success=(i == 14)))
    # Deliberately demanding low-and-slow scenario: 10 usernames / 108 seconds,
    # 2 IPs alternate, each about 2.5 attempts/min. The starter rules provide
    # device evidence, but their +25 score does not guarantee an intervention.
    for i in range(10):
        key = f"stuff-h-{i:02}"
        events.append(event(key, 660 + i * 12, "stuffing", "HARD",
                            ip_address=f"203.0.113.{40 + (i % 2)}",
                            device_id=f"{prefix}-stuff-h-device", document_path=str(document(key)),
                            login_success=(i == 9)))

    for i in range(15):
        key = f"synthetic-e-{i:02}"
        events.append(event(key, 95 + i * 91, "synthetic", "EASY", declared_age=61,
                            issue_date="2031-01-01", expiry_date="2021-01-01",
                            document_path=str(document(key))))

    # Existing genuine mock documents, reused by DIFFERENT identities. Resaving
    # changes SHA, while retaining visual content. No crop-robustness claim.
    for i in range(10):
        original = document(f"legit-{i + 3:03}")
        reuse_path = original
        if i % 2 and not research_documents:
            reuse_path = image_dir / f"reuse-near-{i:02}.jpg"
            with Image.open(original) as source:
                source.resize((720, 450)).save(reuse_path, "JPEG", quality=88)
        events.append(event(f"synthetic-h-{i:02}", 800 + i * 35, "synthetic", "HARD",
                            phone=f"MOCK-SHARED-{prefix}", device_id=f"{prefix}-shared-reuse-device",
                            document_path=str(reuse_path)))

    # Each tampered image has a unique base within this split. No reused image
    # is mislabeled as forgery, and no near-duplicate base crosses the splits.
    for i in range(25):
        variant = "EASY" if i < 15 else "HARD"
        key = f"forged-{i:02}"
        events.append(event(key, 55 + i * 69, "forged", variant,
                            document_path=str(document(key, variant))))
    events.sort(key=lambda row: (row["timestamp"], row["attempt_id"]))
    if research_documents:
        from simulator.research_evidence import attach_research_evidence
        return attach_research_evidence(events, split, seed)
    return events
