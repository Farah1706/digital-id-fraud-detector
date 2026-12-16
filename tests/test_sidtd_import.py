import csv
import io
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from model.dataset import validate_manifest
from model.import_sidtd import PARTITION_FILES, audit_archives, import_archives


def archives(tmp_path, *, missing=False, overlap=False, donor_overlap=False, unsafe=False):
    templates = tmp_path / "templates.zip"
    holdout = tmp_path / "holdout.zip"
    assignments = {split: [] for split in PARTITION_FILES}
    with zipfile.ZipFile(templates, "w") as archive:
        if unsafe:
            archive.writestr("../escape.txt", "never extract")
        for index, split in enumerate(PARTITION_FILES):
            for forged in (False, True):
                kind = "fakes" if forged else "reals"
                source = f"abc_id_{index * 2 + int(forged):02}"
                if overlap and split == "test" and forged:
                    source = "abc_id_00"
                stem = source + ("_fake_0_0" if forged else "")
                path = f"templates/Images/{kind}/{stem}.jpg"
                assignments[split].append({"label_name": kind, "label": int(forged), "image_path": path})
                if missing and forged:
                    continue
                image = Image.fromarray(np.random.default_rng(index * 2 + int(forged)).integers(0, 256, (224, 224, 3), dtype=np.uint8))
                data = io.BytesIO()
                image.save(data, format="JPEG")
                archive.writestr(path, data.getvalue())
                if forged:
                    annotation = {"name": stem, "src": source + ".jpg", "second_src": "None"}
                    if donor_overlap and split == "test":
                        annotation["second_src"] = "abc_id_00.jpg"
                    archive.writestr(f"templates/Annotations/fakes/{stem}.json", json.dumps(annotation))
    with zipfile.ZipFile(holdout, "w") as archive:
        for split, rows in assignments.items():
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, ["label_name", "label", "image_path"])
            writer.writeheader()
            writer.writerows(rows)
            archive.writestr(PARTITION_FILES[split], buffer.getvalue())
    return templates, holdout, assignments


def test_official_assignments_preserved_exactly(tmp_path):
    templates, holdout, assignments = archives(tmp_path)
    destination = tmp_path / "imported"
    report = import_archives(templates, holdout, destination)
    records, _ = validate_manifest(destination / "manifest.csv")
    actual = {(row["path"], row["split"], row["label"]) for row in records}
    expected = {(row["image_path"], split, "forged" if row["label"] else "bona_fide")
                for split, rows in assignments.items() for row in rows}
    assert actual == expected and report["status"] == "Ready"


def test_mismatched_archive_never_extracts_or_drops_missing_rows(tmp_path):
    templates, holdout, _ = archives(tmp_path, missing=True)
    rows, report = audit_archives(templates, holdout)
    assert len(rows) == 6 and report["missing_image_count"] == 3
    with pytest.raises(ValueError, match="absent"):
        import_archives(templates, holdout, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()


@pytest.mark.parametrize("option", ["overlap", "donor_overlap"])
def test_base_and_annotation_donor_leakage_rejected_before_extract(tmp_path, option):
    templates, holdout, _ = archives(tmp_path, **{option: True})
    _, report = audit_archives(templates, holdout)
    assert report["source_overlap_count"] == 1
    assert report["source_overlap_pairs"]["train/test"] == 1
    with pytest.raises(ValueError, match="overlap"):
        import_archives(templates, holdout, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()


def test_unsafe_zip_path_rejected_before_extract(tmp_path):
    templates, holdout, _ = archives(tmp_path, unsafe=True)
    with pytest.raises(ValueError, match="Unsafe archive path"):
        import_archives(templates, holdout, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()
