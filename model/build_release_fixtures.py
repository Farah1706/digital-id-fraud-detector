"""Build the compact release fixture package from a full SIDTD grouped catalog.

The 1.3 GB SIDTD corpus is too large to ship, but the replay should still run
the real document classifier and the real face matcher.  This tool copies a small, auditable subset of held-out SIDTD
rows into ``release_fixtures/`` so the shipped code can be evaluated offline.

Selection rules, in order:

1.  Only ``validation`` and ``test`` rows of the grouped source-disjoint
    partition are eligible.  ``train`` rows are never copied, so no training
    image can become an evaluation sample.
2.  The ``validation`` partition supplies the release validation cohort and the
    ``test`` partition supplies the frozen final cohort.  Source families are
    already disjoint across those partitions, which keeps demo tuning away from
    the final fixtures.
3.  Bona-fide pools are restricted to the smallest template families purely to
    bound the package size.  The same size rule is applied to both classes and
    never consults a model score.
4.  A fixture must yield exactly one usable face in the document and in the
    portrait crop.  This is a face-pipeline property applied identically to
    bona-fide and forged rows.  No document-classifier output is consulted, so
    forged selection cannot be tuned towards a flattering CNN result.

Every copied file keeps its original bytes.  Re-encoding would change exactly
the JPEG statistics the document classifier is sensitive to.

Usage::

    python -m model.build_release_fixtures --source ../digital_id_fraud_detector
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import config

# Smallest SIDTD template families; chosen only to bound the package size.
COMPACT_TEMPLATES = ("est_id", "svk_id", "fin_id", "grc_passport", "rus_internalpassport", "esp_id")
BUILDER_SEED = 970413
PARTITIONS = {"validation": "validation", "final": "test"}
# Credential stuffing targets accounts that already exist, so those events
# borrow the victim's control identity and document instead of needing a pool
# of their own. Fabricated synthetic applicants and the reuse and biometric
# scenarios each need dedicated documents.
BONA_POOLS = {"control": 20, "synthetic_date": 15, "reuse": 5, "biometric": 4}
# The held-out partitions expose only ten and eleven distinct Crop_and_Replace
# source documents, so the coarse-edit cohort is capped at ten distinct sources
# and the subtle text-edit cohort supplies the rest of the 25 forgeries.
FORGED_POOL = {"Crop_and_Replace": 10, "Inpaint_and_Rewrite": 15}
# Guaranteed template coverage before the size preference applies.
MIN_PER_TEMPLATE = 3
# A 16x16 detail hash this close means the same underlying document content
# rather than two different cards sharing one template layout.
AUDIT_SAME_CONTENT_DETAIL_DISTANCE = 6


def _order(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def portrait_crop(image, rect, seed: int):
    """Deterministic in-memory portrait proxy; shared with the replay adapter."""
    from PIL import ImageEnhance

    x, y, w, h = (int(rect[key]) for key in ("x", "y", "width", "height"))
    if min(x, y) < 0 or min(w, h) < 40 or x + w > image.width or y + h > image.height:
        raise ValueError("portrait annotation outside the document")
    rng = random.Random(seed)
    dx, dy = int(w * rng.uniform(0, .015)), int(h * rng.uniform(0, .015))
    portrait = image.crop((x + dx, y + dy, x + w - dx, y + h - dy))
    portrait.thumbnail((400, 400))
    portrait = ImageEnhance.Brightness(portrait).enhance(rng.uniform(.94, 1.06))
    buffer = io.BytesIO()
    portrait.save(buffer, "JPEG", quality=rng.randint(85, 95))
    return buffer.getvalue()


def _face_usable(raw: bytes, rect: dict) -> bool:
    """One usable face in the document and in its portrait crop."""
    from detectors import face_verification
    from detectors.document_fraud import decode_image

    image, _, error = decode_image(raw)
    if image is None:
        return False
    try:
        selfie = portrait_crop(image, rect, BUILDER_SEED)
    except ValueError:
        return False
    result = face_verification.verify(raw, selfie)
    return result["verdict"] != "UNAVAILABLE"


def _diverse_then_compact(rows: list[dict], size_of) -> list[dict]:
    """Guarantee template coverage first, then prefer the smallest files.

    Both stages are label-blind. The size preference exists only so the shipped
    package stays small.
    """
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["template"]].append(row)
    for name in grouped:
        grouped[name].sort(key=lambda r: (size_of(r), _order(BUILDER_SEED, r["path"])))
    order = sorted(grouped)
    ordered: list[dict] = []
    for _ in range(MIN_PER_TEMPLATE):
        for name in order:
            if grouped[name]:
                ordered.append(grouped[name].pop(0))
    remaining = [row for name in order for row in grouped[name]]
    remaining.sort(key=lambda r: (size_of(r), _order(BUILDER_SEED, r["path"])))
    return ordered + remaining


def _deal(pool_sizes: dict[str, int]) -> list[str]:
    """Deterministic interleave so every pool receives a comparable mix."""
    sequence = [name for name, count in pool_sizes.items() for _ in range(count)]
    random.Random(BUILDER_SEED).shuffle(sequence)
    return sequence


def select(source_root: Path, partition: str, verify_faces: bool) -> tuple[list[dict], list[dict]]:
    catalog_path = source_root / "data" / "sidtd" / "balanced" / "catalog.json"
    rows = json.loads(catalog_path.read_text(encoding="utf-8"))
    rows = [row for row in rows if row["split"] == partition]
    base = catalog_path.parent
    size_of = lambda row: (base / row["path"]).stat().st_size

    def eligible(row):
        path = (base / row["path"]).resolve()
        if not path.is_file() or not row.get("photo"):
            return False
        if verify_faces and not _face_usable(path.read_bytes(), row["photo"]):
            return False
        return True

    bona = _diverse_then_compact(
        [r for r in rows if r["label"] == "bona_fide" and r["template"] in COMPACT_TEMPLATES], size_of)
    wanted = _deal(BONA_POOLS)
    chosen_bona: list[dict] = []
    used_groups: set[str] = set()
    for row in bona:
        if not wanted:
            break
        if row["base_document_id"] in used_groups or not eligible(row):
            continue
        chosen_bona.append(dict(row, pool=wanted.pop(0)))
        used_groups.add(row["base_document_id"])
    if wanted:
        raise ValueError(f"{partition}: {len(wanted)} bona-fide fixture slots could not be filled")

    # Each forgery comes from a distinct source document. A forgery may share a
    # source group with a bona-fide fixture of the same cohort: that pairing is
    # a clean card and its tampered copy, which is what the document classifier
    # is supposed to separate. Cohorts stay disjoint, so it is not leakage.
    chosen_forged: list[dict] = []
    forged_groups: set[str] = set()
    for subtype, count in FORGED_POOL.items():
        pool: list[dict] = []
        candidates = _diverse_then_compact([r for r in rows if r["label"] == "forged" and r["subtype"] == subtype], size_of)
        for row in candidates:
            if len(pool) >= count:
                break
            if row["base_document_id"] in forged_groups or not eligible(row):
                continue
            pool.append(dict(row, pool="forged"))
            forged_groups.add(row["base_document_id"])
        if len(pool) < count:
            raise ValueError(f"{partition}: only {len(pool)} usable {subtype} forgeries, need {count}")
        chosen_forged.extend(pool)
    return chosen_bona, chosen_forged


def near_duplicate_audit(entries: list[dict], root: Path) -> dict:
    """Exact-content and perceptual screening across cohorts and pools."""
    import imagehash
    from PIL import Image

    records = []
    for entry in entries:
        path = root / entry["path"]
        raw = path.read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB")
            records.append({
                "path": entry["path"], "cohort": entry["cohort"], "pool": entry["pool"],
                "label": entry["label"], "group": entry["base_document_id"],
                "sha256": _sha256(raw),
                "phash": int(str(imagehash.phash(rgb)), 16),
                "dhash": int(str(imagehash.dhash(rgb, hash_size=16)), 16),
            })
    exact: dict[str, list[str]] = defaultdict(list)
    for record in records:
        exact[record["sha256"]].append(record["path"])
    duplicate_files = {digest: paths for digest, paths in exact.items() if len(paths) > 1}

    same_content, template_proximity, same_group_cross_cohort = [], [], []
    for i, left in enumerate(records):
        for right in records[i + 1:]:
            phash_distance = (left["phash"] ^ right["phash"]).bit_count()
            dhash_distance = (left["dhash"] ^ right["dhash"]).bit_count()
            if left["group"] == right["group"] and left["cohort"] != right["cohort"]:
                same_group_cross_cohort.append([left["path"], right["path"]])
            if phash_distance > config.PHASH_MAX_DISTANCE:
                continue
            item = {"a": left["path"], "b": right["path"], "cohorts": [left["cohort"], right["cohort"]],
                    "pools": [left["pool"], right["pool"]], "labels": [left["label"], right["label"]],
                    "phash_distance": phash_distance, "dhash_distance": dhash_distance}
            if dhash_distance <= AUDIT_SAME_CONTENT_DETAIL_DISTANCE:
                item["expected_forgery_source_pair"] = (
                    left["group"] == right["group"] and left["cohort"] == right["cohort"]
                    and left["label"] != right["label"])
                same_content.append(item)
            else:
                template_proximity.append(item)
    blocking = [item for item in same_content
                if item["cohorts"][0] != item["cohorts"][1] or not item["expected_forgery_source_pair"]]
    return {
        "files": len(records),
        "exact_sha256_duplicates": duplicate_files,
        "shared_source_group_across_cohorts": same_group_cross_cohort,
        "forgery_source_pairs": [item for item in same_content if item["expected_forgery_source_pair"]],
        "unexpected_same_content_pairs": blocking,
        "template_proximity_pairs": template_proximity,
        "thresholds": {
            "phash_max_distance": config.PHASH_MAX_DISTANCE,
            "same_content_detail_hash_distance": AUDIT_SAME_CONTENT_DETAIL_DISTANCE,
            "runtime_detail_hash_max_distance": config.DOCUMENT_DETAIL_HASH_MAX_DISTANCE,
        },
        "criteria": [
            "fail on identical SHA-256 between two fixtures",
            "fail on a source group shared by the validation cohort and the final cohort",
            f"fail on any same-content pair, within pHash {config.PHASH_MAX_DISTANCE} and 16x16 detail hash "
            f"{AUDIT_SAME_CONTENT_DETAIL_DISTANCE}, that is not a forgery beside its own source document "
            "inside one cohort",
        ],
        "passed": not duplicate_files and not same_group_cross_cohort and not blocking,
        "note": ("Different SIDTD cards of one template family sit close in pHash while staying far apart on the "
                 "16x16 detail hash. Those pairs are reported as template proximity and are the reason this system "
                 "does not score pHash reuse. They are not leakage, because the source groups differ. A forgery "
                 "shipped beside its own untampered source document inside one cohort is the intended clean/tampered "
                 "pairing for the document classifier and never crosses the validation and final boundary."),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Project folder holding the full SIDTD grouped catalog")
    parser.add_argument("--output", default="release_fixtures")
    parser.add_argument("--skip-face-check", action="store_true",
                        help="Skip MTCNN screening; only for a fast structural dry run")
    args = parser.parse_args(argv)

    source_root = Path(args.source).resolve()
    output = (config.PROJECT_ROOT / args.output).resolve()
    if not output.is_relative_to(config.PROJECT_ROOT):
        raise ValueError("Fixture output must stay inside the project")
    documents = output / "documents"
    if documents.exists():
        shutil.rmtree(documents)
    documents.mkdir(parents=True)
    (output / "audit").mkdir(parents=True, exist_ok=True)

    catalog: list[dict] = []
    provenance_rows: list[dict] = []
    source_catalog = source_root / "data" / "sidtd" / "balanced" / "catalog.json"
    base = source_catalog.parent
    for cohort, partition in PARTITIONS.items():
        bona, forged = select(source_root, partition, not args.skip_face_check)
        for row in bona + forged:
            source_path = (base / row["path"]).resolve()
            name = f"{cohort}/{row['label']}/{Path(row['path']).name}"
            target = documents / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target)
            raw = target.read_bytes()
            entry = {
                "path": f"documents/{name}", "cohort": cohort, "split": partition,
                "pool": row["pool"], "label": row["label"], "subtype": row["subtype"],
                "template": row["template"], "nationality": row["nationality"],
                "base_document_id": row["base_document_id"], "source": row["source"],
                "sources": row["sources"], "field": row.get("field", ""), "photo": row["photo"],
                "sha256": _sha256(raw), "bytes": len(raw),
            }
            catalog.append(entry)
            provenance_rows.append({"fixture": entry["path"], "source_relative": row["path"],
                                    "sha256": entry["sha256"], "bytes": entry["bytes"]})

    (output / "catalog.json").write_text(json.dumps(catalog, indent=1), encoding="utf-8")
    audit = near_duplicate_audit(catalog, output)
    (output / "audit" / "near_duplicate_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for entry in catalog:
        counts[entry["cohort"]][entry["pool"]] += 1
    provenance = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "builder_seed": BUILDER_SEED,
        "source_dataset": "SIDTD grouped source-disjoint competition partition",
        "source_catalog_sha256": _sha256(source_catalog.read_bytes()),
        "eligible_source_splits": ["validation", "test"],
        "excluded_source_split": "train",
        "cohort_to_source_split": PARTITIONS,
        "compact_template_families": list(COMPACT_TEMPLATES),
        "bona_pool_sizes": BONA_POOLS,
        "forged_pool_sizes": FORGED_POOL,
        "selection_rules": [
            "train rows are never eligible, so no training image becomes an evaluation sample",
            "validation-cohort and final-cohort fixtures come from source-disjoint partitions",
            "bona-fide families restricted to the smallest templates to bound package size",
            "forged rows ordered by file size inside each subtype; no classifier output is consulted",
            "every fixture must yield one usable face in the document and in its portrait crop",
            "original bytes are copied unmodified so JPEG statistics are preserved",
        ],
        "counts": {cohort: dict(pools) for cohort, pools in counts.items()},
        "total_bytes": sum(row["bytes"] for row in provenance_rows),
        "files": provenance_rows,
        "near_duplicate_audit_passed": audit["passed"],
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({"files": len(catalog), "megabytes": round(provenance["total_bytes"] / 1e6, 1),
                      "counts": provenance["counts"], "audit_passed": audit["passed"]}, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
