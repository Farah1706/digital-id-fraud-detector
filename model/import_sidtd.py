"""Audit official SIDTD template archives; import only a compatible, independent split.

Reads archive metadata and small annotation/partition files before any image is
extracted. Never remaps forgery names, regenerates partitions, or drops rows.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

from model.dataset import project_path, validate_manifest

PARTITION_FILES = {
    "train": "split_normal/train_split_SIDTD.csv",
    "validation": "split_normal/val_split_SIDTD.csv",
    "test": "split_normal/test_split_SIDTD.csv",
}
LABELS = {"reals": ("bona_fide", "0"), "fakes": ("forged", "1")}


def _safe_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe archive path: {name}")
    return path


def _small_file(archive, name):
    if archive.getinfo(name).file_size > 8 * 1024 * 1024:
        raise ValueError(f"Unexpectedly large partition/annotation: {name}")
    return archive.read(name)


def audit_archives(templates_path, holdout_path):
    """Return a complete audit, including missing paths and source-group overlaps."""
    rows, issues = [], []
    with zipfile.ZipFile(templates_path) as images, zipfile.ZipFile(holdout_path) as partitions:
        for archive in (images, partitions):
            for info in archive.infolist():
                _safe_name(info.filename)
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Archive contains duplicate member names")
        available = {name for name in images.namelist()
                     if name.startswith("templates/Images/") and name.lower().endswith((".jpg", ".png", ".jpeg"))}
        source_splits = defaultdict(lambda: defaultdict(list))
        filename_splits = defaultdict(lambda: defaultdict(list))
        seen = {}
        missing_annotations = []
        for split, csv_name in PARTITION_FILES.items():
            reader = csv.DictReader(io.StringIO(_small_file(partitions, csv_name).decode("utf-8-sig")))
            if not {"label_name", "label", "image_path"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Unexpected official CSV columns: {csv_name}")
            for number, raw in enumerate(reader, 2):
                path = _safe_name(raw["image_path"])
                kind = raw["label_name"]
                if kind not in LABELS or raw["label"] != LABELS[kind][1]:
                    raise ValueError(f"Inconsistent label at {csv_name}:{number}")
                if len(path.parts) != 4 or path.parts[:3] != ("templates", "Images", kind):
                    raise ValueError(f"Unexpected template image path: {path}")
                path_name = str(path)
                if path_name in seen:
                    issues.append(f"Repeated image assignment: {path_name} ({seen[path_name]}, {split})")
                seen[path_name] = split
                filename_source = path.stem.split("_fake_", 1)[0]
                filename_splits[filename_source][split].append(path_name)
                sources = {filename_source}
                if kind == "fakes" and path_name in available:
                    annotation_name = f"templates/Annotations/fakes/{path.stem}.json"
                    if annotation_name not in images.namelist():
                        missing_annotations.append(annotation_name)
                    else:
                        annotation = json.loads(_small_file(images, annotation_name))
                        if annotation.get("name") != path.stem or not annotation.get("src"):
                            raise ValueError(f"Invalid forgery provenance: {annotation_name}")
                        for key in ("src", "second_src"):
                            value = annotation.get(key)
                            if value and value != "None":
                                sources.add(_safe_name(value).stem)
                for source in sources:
                    source_splits[source][split].append(path_name)
                rows.append({"path": path_name, "label": LABELS[kind][0],
                             "base_document_id": filename_source, "split": split,
                             "source_document_ids": sorted(sources), "available": path_name in available})
        missing = [row["path"] for row in rows if not row["available"]]
        overlaps = {source: dict(assignment) for source, assignment in source_splits.items() if len(assignment) > 1}
        filename_overlaps = {source: assignment for source, assignment in filename_splits.items() if len(assignment) > 1}
        if missing:
            issues.append(f"{len(missing)} official image paths are absent from the templates archive")
        if overlaps:
            issues.append(f"{len(overlaps)} filename/source-document families overlap across official partitions")
        if missing_annotations:
            issues.append(f"{len(missing_annotations)} matched forgeries lack source annotations")
        counts = {split: dict(Counter(row["label"] for row in rows if row["split"] == split)) for split in PARTITION_FILES}
        if any(set(counts[split]) != {"bona_fide", "forged"} for split in PARTITION_FILES):
            issues.append("Each official partition must contain both classes")
        report = {
            "status": "Blocked" if issues else "Compatible — content checks pending",
            "templates_archive": str(Path(templates_path).resolve()),
            "holdout_archive": str(Path(holdout_path).resolve()),
            "archive_image_count": len(available),
            "archive_counts": dict(Counter(PurePosixPath(name).parts[2] for name in available)),
            "official_row_count": len(rows), "official_counts": counts,
            "matched_image_count": len(rows) - len(missing), "missing_image_count": len(missing),
            "missing_paths": missing, "unreferenced_image_count": len(available - set(seen)),
            "filename_source_group_count": len(filename_splits),
            "filename_source_overlap_count": len(filename_overlaps),
            "source_overlap_count": len(overlaps), "source_overlaps": overlaps,
            "source_overlap_pairs": {f"{a}/{b}": sum(a in splits and b in splits for splits in source_splits.values())
                                     for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))},
            "missing_annotations": missing_annotations, "issues": issues,
            "provenance_audit_complete": not missing and not missing_annotations,
            "provenance_scope": "Filename families plus src/second_src annotations for matched forgeries. Missing forged images prevent a complete provenance/content audit.",
            "partition_sha256": {split: hashlib.sha256(_small_file(partitions, name)).hexdigest()
                                  for split, name in PARTITION_FILES.items()},
            "content_checks": "Not run: archive/path/provenance audit precedes image extraction",
            "assignment_policy": "Exact official rows; no remapping, random split, or silently dropped images",
            "scope": "SIDTD is synthetic research data. It does not validate performance on Emirates ID.",
        }
    return rows, report


def import_archives(templates_path, holdout_path, destination):
    destination = project_path(destination)
    rows, report = audit_archives(templates_path, holdout_path)
    if report["issues"]:
        raise ValueError("; ".join(report["issues"]))
    # Refuse overwriting a previous import. Extraction never touches the originals.
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Import destination must be empty; choose a new project subfolder")
    destination.mkdir(parents=True, exist_ok=True)
    # Union all source/donor relationships so training's group check includes both.
    parents = {}
    def root(item):
        parents.setdefault(item, item)
        if parents[item] != item:
            parents[item] = root(parents[item])
        return parents[item]
    for row in rows:
        ids = row["source_document_ids"]
        for source in ids:
            parents[root(source)] = root(ids[0])
    with zipfile.ZipFile(templates_path) as images, zipfile.ZipFile(holdout_path) as partitions:
        for row in rows:
            target = project_path(destination / row["path"])
            if not target.is_relative_to(destination):
                raise ValueError("Image path escaped import destination")
            target.parent.mkdir(parents=True, exist_ok=True)
            with images.open(row["path"]) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            row["base_document_id"] = root(row["base_document_id"])
        for name in PARTITION_FILES.values():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_small_file(partitions, name))
    candidate = destination / "manifest.pending.csv"
    with candidate.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, ["path", "label", "base_document_id", "split"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    _, content_report = validate_manifest(candidate)
    candidate.replace(destination / "manifest.csv")
    report.update(status="Ready", content_checks=content_report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", required=True, help="Local templates ZIP (read only)")
    parser.add_argument("--holdout", required=True, help="Local official hold-out ZIP (read only)")
    parser.add_argument("--report-dir", default="outputs/sidtd_audit")
    parser.add_argument("--extract", action="store_true", help="Import only if all archive/provenance checks pass")
    parser.add_argument("--destination", default="data/sidtd/official")
    args = parser.parse_args(argv)
    try:
        rows, report = audit_archives(args.templates, args.holdout)
        output = project_path(args.report_dir)
        output.mkdir(parents=True, exist_ok=True)
        if args.extract and not report["issues"]:
            report = import_archives(args.templates, args.holdout, args.destination)
        (output / "archive_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with (output / "official_assignments.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps({key: report[key] for key in ("status", "archive_image_count", "official_row_count",
                         "matched_image_count", "missing_image_count", "source_overlap_count", "issues")}, indent=2))
        print(f"Audit saved to {output}")
        return 2 if report["issues"] else 0
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"SIDTD import unavailable: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
