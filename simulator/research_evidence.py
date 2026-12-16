"""Bind the compact release fixture package onto the generated scenario.

The scenario itself lives in ``traffic_generator``: timings, addresses, devices,
login outcomes and declared dates. This module only decides which real held-out
document and which synthetic portrait each event carries, so every layer of the
shipped system is exercised by real files rather than by placeholders.

Fixture pools come from ``release_fixtures/catalog.json`` and are documented in
``release_fixtures/README.md``:

``control``
    Existing account holders. Legitimate events reuse these identities across
    sessions, and credential-stuffing events target them, because stuffing is an
    attack on accounts that already exist.
``synthetic_date``
    Fabricated applicants whose declared dates contradict the document.
``reuse``
    Cross-record abuse. Each document is presented by two different claimed
    identities, so the later attempt meets the exact SHA-256 reuse rule.
``biometric``
    Same-identity and different-identity face pairs.
``forged``
    Held-out SIDTD forgeries that pass through the real document classifier.

Portrait proxies are cropped from the document in memory and never written to
disk. Attack labels are attached by the generator for scoring only; nothing in
this module is read by a detector.
"""
from __future__ import annotations

import hashlib
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

import config

_LEGACY_PORTRAIT_ROOT = config.PROJECT_ROOT / "data/sidtd/grouped/Images/reals"


def _catalog_path() -> Path:
    return Path(config.SIDTD_REPLAY_CATALOG)


def _fixture_root() -> Path:
    return _catalog_path().parent


def _portrait_roots() -> list[Path]:
    roots = [_fixture_root().resolve()]
    if _LEGACY_PORTRAIT_ROOT.is_dir():
        roots.append(_LEGACY_PORTRAIT_ROOT.resolve())
    return roots


def _project_path(path: str | Path) -> Path:
    raw = Path(path)
    if not raw.is_absolute():
        raw = config.PROJECT_ROOT / raw
    resolved = raw.resolve()
    if not resolved.is_relative_to(config.PROJECT_ROOT.resolve()):
        raise ValueError(f"Fixture path must stay inside the project: {resolved}")
    return resolved


def load_pools(split: str, seed: int) -> dict[str, list[dict]]:
    """Return this split's fixture pools in a deterministic, seeded order."""
    catalog_path = _catalog_path()
    if not catalog_path.is_file():
        raise ValueError("Release fixture catalog missing; run model.build_release_fixtures "
                         "or use the explicitly labelled illustration baseline")
    cohort = "validation" if split == "validation" else "final"
    catalog_rows = json.loads(catalog_path.read_text(encoding="utf-8"))
    rows = [row for row in catalog_rows if row["cohort"] == cohort]
    if not rows:
        raise ValueError(f"Release fixture catalog has no {cohort} cohort")
    # Verify the bytes at runtime. A copied or modified fixture must fail closed
    # instead of silently changing the measured cohort under the same catalog.
    for row in rows:
        recorded = row.get("sha256")
        if not isinstance(recorded, str) or len(recorded) != 64:
            raise ValueError(f"Fixture catalog entry has no valid SHA-256: {row.get('path', '<unknown>')}")
        fixture = _project_path(_fixture_root() / row["path"])
        if not fixture.is_file():
            raise ValueError(f"Fixture bytes are missing: {row.get('path', '<unknown>')}")
        digest = hashlib.sha256()
        with fixture.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != recorded.lower():
            raise ValueError(f"Fixture SHA-256 integrity check failed: {row.get('path', '<unknown>')}")
    pools: dict[str, list[dict]] = {}
    for row in rows:
        pools.setdefault(row["pool"], []).append(row)
    for name, pool in pools.items():
        pool.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['path']}".encode()).hexdigest())
    return pools


def _identity(split: str, seed: int, row: dict) -> str:
    return f"{split}-{seed}-identity-{row['source']}"


def _apply(event: dict, row: dict, *, portrait_from: dict | None = None, stable_index: int = 0) -> None:
    """Attach a fixture document and the portrait that the selfie is cropped from."""
    donor = portrait_from or row
    event["document_path"] = _project_path(_fixture_root() / row["path"]).relative_to(config.PROJECT_ROOT.resolve()).as_posix()
    event["selfie_source"] = _project_path(_fixture_root() / donor["path"]).relative_to(config.PROJECT_ROOT.resolve()).as_posix()
    event["selfie_photo_rect"] = donor["photo"]
    event["selfie_transform_seed"] = int(
        hashlib.sha256(f"{event.get('_replay_seed', 0)}:{stable_index}:{donor['path']}".encode()).hexdigest()[:8], 16)
    event["research_source_group"] = row["base_document_id"]
    event["document_cohort"] = f"SIDTD held-out {row['cohort']} fixture · pool {row['pool']}"


def attach_research_evidence(events: list[dict], split: str, seed: int) -> list[dict]:
    pools = load_pools(split, seed)
    for event in events:
        # Run IDs are intentionally random; this seed is the stable namespace
        # used for deterministic transforms and input digests.
        event["_replay_seed"] = int(seed)
    for name, needed in (("control", 1), ("synthetic_date", 1), ("reuse", 2), ("biometric", 2), ("forged", 25)):
        if len(pools.get(name, [])) < needed:
            raise ValueError(f"Release fixture pool '{name}' is too small for the scenario")
    control, dated = pools["control"], pools["synthetic_date"]
    reuse, biometric, forged = pools["reuse"], pools["biometric"], pools["forged"]

    legit = sorted((e for e in events if e["attack_type"] == "legitimate"), key=lambda e: e["timestamp"])
    for index, event in enumerate(legit):
        row = control[index % len(control)]
        event["user_id"] = _identity(split, seed, row)
        _apply(event, row, stable_index=index)

    stuffing = sorted((e for e in events if e["attack_type"] == "stuffing"), key=lambda e: e["timestamp"])
    for index, event in enumerate(stuffing):
        # Stuffing targets live accounts, so the claimed identity, phone and
        # document on file belong to the victim while the attempt keeps the
        # attacker's own address, device and username fan-out.
        victim = control[(index * 7 + 3) % len(control)]
        event["user_id"] = _identity(split, seed, victim)
        event["phone"] = f"MOCK-PHONE-{split}-{seed}-{victim['source']}"
        _apply(event, victim, stable_index=10_000 + index)

    fabricated = sorted((e for e in events if e["attack_type"] == "synthetic" and e["attack_variant"] == "EASY"),
                        key=lambda e: e["timestamp"])
    for index, event in enumerate(fabricated):
        _apply(event, dated[index % len(dated)], stable_index=20_000 + index)

    shared = sorted((e for e in events if e["attack_type"] == "synthetic" and e["attack_variant"] == "HARD"),
                    key=lambda e: e["timestamp"])
    for index, event in enumerate(shared):
        # Two claimed identities present the same document; the later attempt is
        # the one that meets the exact-hash reuse rule.
        _apply(event, reuse[(index // 2) % len(reuse)], stable_index=30_000 + index)

    tampered = sorted((e for e in events if e["attack_type"] == "forged"), key=lambda e: e["timestamp"])
    for index, event in enumerate(tampered):
        row = forged[index % len(forged)]
        event["user_id"] = _identity(split, seed, row)
        event["attack_variant"] = "EASY" if row["subtype"] == "Crop_and_Replace" else "HARD"
        _apply(event, row, stable_index=40_000 + index)

    template = legit[0] if legit else events[0]
    for index in range(20):
        document_row = biometric[index % len(biometric)]
        donor = biometric[(index + 1) % len(biometric)]
        if donor["source"] == document_row["source"]:
            raise ValueError("Biometric mismatch fixture resolved to a single identity")
        event = dict(template)
        event.update(
            attempt_id=f"{template['run_id']}-biometric-{index:02}",
            timestamp=legit[min(110 + index, len(legit) - 1)]["timestamp"] if legit else template["timestamp"],
            user_id=_identity(split, seed, document_row),
            username=f"mock_user_biometric_{index:02}",
            device_id=f"{split}-{seed}-biometric-device-{index}",
            ip_address=f"192.0.2.{100 + index}",
            phone=f"MOCK-PHONE-{split}-{seed}-biometric-{index:02}",
            attack_type="biometric", attack_variant="EASY" if index < 10 else "HARD",
        )
        _apply(event, document_row, portrait_from=donor, stable_index=50_000 + index)
        events.append(event)
    return sorted(events, key=lambda row: (row["timestamp"], row["attempt_id"]))


def selfie_proxy(event: dict) -> bytes | None:
    """Crop the annotated portrait from a catalogued fixture; nothing is saved."""
    source = event.get("selfie_source")
    if not source:
        return None
    path = _project_path(source)
    if not any(path.is_relative_to(root) for root in _portrait_roots()):
        raise ValueError("Synthetic portrait source must be a catalogued release fixture")
    rect = event.get("selfie_photo_rect")
    if not rect or rect.get("name") != "rect":
        return None
    from detectors.document_fraud import decode_image

    image, _, error = decode_image(path.read_bytes())
    if image is None:
        raise ValueError(error)
    x, y, w, h = (int(rect[key]) for key in ("x", "y", "width", "height"))
    if min(x, y) < 0 or min(w, h) < 40 or x + w > image.width or y + h > image.height:
        raise ValueError("Invalid synthetic portrait annotation")
    rng = random.Random(event["selfie_transform_seed"])
    dx, dy = int(w * rng.uniform(0, .015)), int(h * rng.uniform(0, .015))
    portrait = image.crop((x + dx, y + dy, x + w - dx, y + h - dy))
    portrait.thumbnail((400, 400))
    portrait = ImageEnhance.Brightness(portrait).enhance(rng.uniform(.94, 1.06))
    buffer = io.BytesIO()
    portrait.save(buffer, "JPEG", quality=rng.randint(85, 95))
    return buffer.getvalue()


def document_proxy(raw: bytes | None, event: dict) -> bytes | None:
    """Optional resave transform; release cohorts submit fixture bytes unchanged."""
    if event.get("document_transform") != "jpeg-resize" or raw is None:
        return raw
    with Image.open(io.BytesIO(raw)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1100, 1100))
        out = io.BytesIO()
        image.save(out, "JPEG", quality=88)
        return out.getvalue()
