"""Build a deterministic, source-grouped SIDTD competition split.

This intentionally does not consume SIDTD's mismatched hold-out CSV. The
template archive is treated as the complete image source; forgery annotation
``src``/``second_src`` links define connected source groups. Every image in a
connected group remains in one partition.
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

import config
from model.dataset import project_path, validate_manifest

SEED = 20260909
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


class UnionFind:
    def __init__(self):
        self.parent = {}

    def add(self, item):
        self.parent.setdefault(item, item)

    def find(self, item):
        self.add(item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[b] = a


def _stem(value):
    return PurePosixPath(value).stem


def _safe_member(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError(f"Unsafe archive member: {value}")
    return path


def _read_annotation(archive, name):
    info = archive.getinfo(name)
    if info.file_size > 2 * 1024 * 1024:
        raise ValueError(f"Forgery annotation is unexpectedly large: {name}")
    value = json.loads(archive.read(name))
    if not value.get("src"):
        raise ValueError(f"Forgery annotation has no source: {name}")
    return value


def _partition_groups(groups, counts):
    targets = {split: {label: counts[label] * RATIOS[split] for label in counts} for split in RATIOS}
    current = {split: Counter() for split in RATIOS}
    # Larger groups first limits rounding drift. Hash ordering gives a stable
    # tie order without depending on ZIP member order.
    ordered = sorted(groups.items(), key=lambda item: (-sum(item[1].values()), hashlib.sha256(f"{SEED}:{item[0]}".encode()).hexdigest()))
    for group, label_counts in ordered:
        scores = {}
        for split in RATIOS:
            after = current[split].copy()
            after.update(label_counts)
            # Fill the partition with the lowest relative occupancy. This
            # keeps the large forged and bona-fide populations balanced even
            # when a connected source group contains mostly one class.
            class_ratios = [after[label] / max(target, 1.0) for label, target in targets[split].items()]
            score = max(class_ratios) + 0.15 * sum(class_ratios)
            # Prefer train only on exact ties, then validation, then test.
            scores[split] = (score, ("train", "validation", "test").index(split))
        selected = min(scores, key=lambda split: scores[split])
        current[selected].update(label_counts)
        groups[group] = dict(label_counts, split=selected)
    return groups, {split: dict(current[split]) for split in RATIOS}


def build_grouped_split(templates_zip, destination=None, report_dir=None):
    destination = project_path(destination or config.PROJECT_ROOT / "data" / "sidtd" / "grouped")
    report_dir = project_path(report_dir or config.PROJECT_ROOT / "outputs" / "sidtd_grouped")
    existing_manifest = destination / "manifest.csv"
    if existing_manifest.is_file():
        # A prior run may have completed extraction but failed while writing its
        # report. Repair that generated report without re-reading or replacing
        # the 1.2 GB extracted image set.
        records, content_report = validate_manifest(existing_manifest, check_near_duplicates=False)
        groups = defaultdict(set)
        for row in records:
            groups[row["base_document_id"]].add(row["split"])
        leakage = {group: sorted(splits) for group, splits in groups.items() if len(splits) > 1}
        report = {"status": "Ready" if not leakage else "Blocked", "split_name": "grouped competition split",
                  "official_sidtd_split": False, "source_archive": str(Path(templates_zip).resolve()),
                  "seed": SEED, "ratios": RATIOS, "images": len(records), "source_groups": len(groups),
                  "split_counts": {split: dict(Counter(r["label"] for r in records if r["split"] == split)) for split in RATIOS},
                  "group_leakage": leakage, "source_annotation_policy": "Union-find over real-image stems and matched fake annotation src/second_src; all related variants stay together.",
                  "near_duplicate_policy": "pHash is a diagnostic only; source-group membership and exact SHA-256 are the leakage checks.",
                  "dataset_scope": "SIDTD template images are synthetic research data and do not validate Emirates ID performance.",
                  "manifest": str(existing_manifest), "manifest_report": content_report,
                  "selection": "No official hold-out CSV used; hold_out_split.zip was mismatched and excluded by design."}
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "grouped_split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Destination is non-empty: {destination}. Remove only this generated folder before rebuilding.")
    rows, fake_sources, uf = [], {}, UnionFind()
    with zipfile.ZipFile(templates_zip) as archive:
        for info in archive.infolist():
            _safe_member(info.filename)
        names = set(archive.namelist())
        image_names = sorted(name for name in names if name.startswith("templates/Images/") and name.lower().endswith(".jpg"))
        if not image_names:
            raise ValueError("Template archive contains no JPEG images")
        for name in image_names:
            kind = PurePosixPath(name).parts[2]
            if kind not in {"reals", "fakes"}:
                raise ValueError(f"Unexpected SIDTD image path: {name}")
            stem = _stem(name)
            uf.add(stem)
            if kind == "fakes":
                annotation_name = f"templates/Annotations/fakes/{stem}.json"
                if annotation_name not in names:
                    raise ValueError(f"Missing annotation for template forgery: {name}")
                annotation = _read_annotation(archive, annotation_name)
                sources = {_stem(annotation["src"])}
                if annotation.get("second_src") and annotation["second_src"] != "None":
                    sources.add(_stem(annotation["second_src"]))
                for source in sources:
                    uf.union(stem, source)
                fake_sources[name] = sorted(sources)
        grouped = defaultdict(list)
        for name in image_names:
            grouped[uf.find(_stem(name))].append(name)
        group_counts = {}
        for group, members in grouped.items():
            group_counts[group] = Counter("forged" if PurePosixPath(name).parts[2] == "fakes" else "bona_fide" for name in members)
        class_counts = Counter(label for members in grouped.values() for label in ("forged" if PurePosixPath(name).parts[2] == "fakes" else "bona_fide" for name in members))
        assigned, assigned_counts = _partition_groups(group_counts, class_counts)
        for name in image_names:
            group = uf.find(_stem(name))
            split = assigned[group]["split"]
            label = "forged" if PurePosixPath(name).parts[2] == "fakes" else "bona_fide"
            target = project_path(destination / "Images" / PurePosixPath(name).parts[2] / PurePosixPath(name).name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            rows.append({"path": str(target.relative_to(destination)).replace("\\", "/"), "label": label,
                         "base_document_id": group, "split": split,
                         "source_document_ids": ",".join(sorted({group, *fake_sources.get(name, [])}))})
    rows.sort(key=lambda row: (row["split"], row["label"], row["path"]))
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, ["path", "label", "base_document_id", "split"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    # SIDTD document families can be visually similar across different source
    # documents (for example the same ID template). Source annotation groups
    # are the leakage boundary; retain pHash as a diagnostic, not an identity
    # rule that would silently discard official template images.
    records, content_report = validate_manifest(manifest, check_near_duplicates=False)
    split_counts = {split: dict(Counter(row["label"] for row in rows if row["split"] == split)) for split in RATIOS}
    group_splits = defaultdict(set)
    for row in rows:
        group_splits[row["base_document_id"]].add(row["split"])
    leakage = {group: sorted(splits) for group, splits in group_splits.items() if len(splits) > 1}
    report = {
        "status": "Ready" if not leakage else "Blocked",
        "split_name": "grouped competition split",
        "official_sidtd_split": False,
        "source_archive": str(Path(templates_zip).resolve()),
        "seed": SEED, "ratios": RATIOS,
        "images": len(rows), "source_groups": len(group_splits), "split_counts": split_counts,
        "group_leakage": leakage, "source_annotation_policy": "Union-find over real-image stems and matched fake annotation src/second_src; all related variants stay together.",
        "near_duplicate_policy": "pHash is reported by the validator as a diagnostic only for this grouped competition split; source-group membership and exact SHA-256 are the leakage checks.",
        "dataset_scope": "SIDTD template images are synthetic research data and do not validate Emirates ID performance.",
        "manifest": str(manifest), "manifest_report": content_report,
        "selection": "No official hold-out CSV used; hold_out_split.zip was mismatched and excluded by design.",
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "grouped_split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (report_dir / "grouped_assignments.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, ["path", "label", "base_document_id", "split"], extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", required=True)
    parser.add_argument("--destination", default="data/sidtd/grouped")
    parser.add_argument("--report-dir", default="outputs/sidtd_grouped")
    args = parser.parse_args(argv)
    try:
        report = build_grouped_split(args.templates, args.destination, args.report_dir)
        print(json.dumps({key: report[key] for key in ("status", "official_sidtd_split", "images", "source_groups", "split_counts", "group_leakage", "manifest")}, indent=2))
        return 0 if report["status"] == "Ready" else 2
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"Grouped SIDTD split unavailable: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
