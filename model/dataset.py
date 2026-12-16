"""Explicit SIDTD partitions with base-document and content leakage checks."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

import config
from detectors.document_fraud import decode_image

CLASS_TO_IDX = {"bona_fide": 0, "forged": 1}
SPLITS = ("train", "validation", "test")


def project_path(path: str | Path) -> Path:
    path = Path(path).resolve()
    if not path.is_relative_to(config.PROJECT_ROOT.resolve()):
        raise ValueError(f"Path must be inside the project: {path}")
    return path


class _HashTree:
    """BK-tree for Hamming-distance queries; avoids comparing every image pair."""
    def __init__(self):
        self.root = None

    def add(self, value, record):
        if self.root is None:
            self.root = (value, [record], {})
            return
        node = self.root
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                node[1].append(record)
                return
            if distance not in node[2]:
                node[2][distance] = (value, [record], {})
                return
            node = node[2][distance]

    def near(self, value, radius):
        stack = [self.root] if self.root is not None else []
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                for record in node[1]:
                    yield record, distance
            stack.extend(child for edge, child in node[2].items() if distance - radius <= edge <= distance + radius)


def validate_manifest(manifest_path: str | Path, *, check_near_duplicates: bool = True) -> tuple[list[dict], dict]:
    """Fail closed on cross-partition identity/hash/pHash overlap.

    CSV columns: path,label,base_document_id,split. Paths are relative to the CSV;
    valid labels are bona_fide/forged; splits train/validation/test. Map SIDTD
    source IDs and partition metadata explicitly; filenames are never guessed.
    """
    manifest_path = project_path(manifest_path)
    if not manifest_path.is_file():
        raise ValueError(f"SIDTD manifest missing: {manifest_path}; provide the dataset and CSV first")
    with manifest_path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"path", "label", "base_document_id", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest requires columns: {', '.join(sorted(required))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest contains no images")
    groups, exact, seen_paths, tree, records = {}, {}, set(), _HashTree(), []
    for number, row in enumerate(rows, start=2):
        item = {key: str(row.get(key) or "").strip() for key in required}
        if not all(item.values()):
            raise ValueError(f"Manifest line {number}: required value is empty")
        if item["label"] not in CLASS_TO_IDX or item["split"] not in SPLITS:
            raise ValueError(f"Manifest line {number}: labels must be bona_fide/forged and splits train/validation/test")
        path = project_path(manifest_path.parent / item["path"])
        if path in seen_paths:
            raise ValueError(f"Duplicate manifest image path: {item['path']}")
        seen_paths.add(path)
        group, split = item["base_document_id"], item["split"]
        if group in groups and groups[group] != split:
            raise ValueError(f"Base-document leakage: {group} occurs in {groups[group]} and {split}")
        groups[group] = split
        if not path.is_file():
            raise ValueError(f"Image missing at manifest line {number}: {path}")
        if path.stat().st_size > config.MAX_DOCUMENT_BYTES:
            raise ValueError(f"Image exceeds configured byte limit: {path}")
        content = path.read_bytes()
        image, _, error = decode_image(content)
        if image is None:
            raise ValueError(f"Invalid training image {path}: {error}")
        sha = hashlib.sha256(content).hexdigest()
        if sha in exact and exact[sha]["split"] != split:
            raise ValueError(f"Exact-image leakage between {item['path']} and {exact[sha]['path']}")
        phash = str(imagehash.phash(image))
        if check_near_duplicates:
            for other, distance in tree.near(int(phash, 16), config.TRAIN_NEAR_DUPLICATE_MAX_DISTANCE):
                if other["split"] != split:
                    raise ValueError(f"Near-duplicate leakage: {item['path']} ({split}) / {other['path']} ({other['split']}), pHash distance {distance}. Reconcile source groups and partitions; do not tune this check on test results.")
        record = {**item, "absolute_path": str(path), "target": CLASS_TO_IDX[item["label"]], "sha256": sha, "phash": phash}
        exact[sha] = record
        tree.add(int(phash, 16), record)
        records.append(record)
    counts = {split: Counter(record["label"] for record in records if record["split"] == split) for split in SPLITS}
    for split in SPLITS:
        if set(counts[split]) != set(CLASS_TO_IDX):
            raise ValueError(f"{split} partition must contain both bona_fide and forged samples")
    fingerprint_rows = [{key: record[key] for key in ("path", "label", "base_document_id", "split", "sha256", "phash")} for record in records]
    fingerprint = hashlib.sha256(json.dumps(fingerprint_rows, sort_keys=True).encode()).hexdigest()
    report = {"manifest": str(manifest_path), "fingerprint": fingerprint, "images": len(records),
              "base_documents": len(groups), "counts": {split: dict(counts[split]) for split in SPLITS},
              "leakage_checks": ["distinct base_document_id across partitions", "SHA-256 across partitions"] + (["standard pHash across partitions"] if check_near_duplicates else []),
              "near_duplicate_max_distance": config.TRAIN_NEAR_DUPLICATE_MAX_DISTANCE,
              "near_duplicate_check": check_near_duplicates,
              "limitation": "pHash is a screening check, not proof of identity independence or crop resistance; source grouping must be reviewed"}
    return records, report


def image_transform(training: bool, input_size: int = 224):
    from torchvision import transforms

    operations = [transforms.Resize((input_size, input_size))]
    if training:
        operations.extend([transforms.RandomAffine(degrees=config.TRAIN_ROTATION_DEGREES,
                           translate=(config.TRAIN_TRANSLATE_FRACTION, config.TRAIN_TRANSLATE_FRACTION),
                           scale=config.TRAIN_SCALE_RANGE, fill=240),
                           transforms.ColorJitter(brightness=config.TRAIN_BRIGHTNESS_JITTER,
                           contrast=config.TRAIN_CONTRAST_JITTER, saturation=config.TRAIN_SATURATION_JITTER)])
    operations.extend([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return transforms.Compose(operations)


class DocumentDataset:
    def __init__(self, records, split, input_size=224, cache=False, input_sampling='whole_image'):
        self.records = [record for record in records if record["split"] == split]
        self.transform = image_transform(training=split == "train", input_size=input_size)
        self.images = []
        self.input_sampling = input_sampling
        self.input_size = input_size
        if cache:
            for record in self.records:
                with Image.open(record['absolute_path']) as source:
                    self.images.append(ImageOps.exif_transpose(source).convert('RGB').resize((input_size, input_size), Image.Resampling.BILINEAR))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        if self.images:
            return self.transform(self.images[index]), record['target']
        with Image.open(record["absolute_path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            if self.input_sampling == 'native_grid_9':
                from model.document_views import native_views
                return native_views(image, self.input_size), record['target']
            return self.transform(image), record["target"]
