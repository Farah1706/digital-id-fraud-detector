import csv

import numpy as np
import pytest
from PIL import Image

import config
from model.dataset import validate_manifest


def dataset_csv(tmp_path):
    rows = []
    for number, (split, label) in enumerate((split, label) for split in ("train", "validation", "test") for label in ("bona_fide", "forged")):
        rng = np.random.default_rng(200 + number)
        image = Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).resize((224, 224))
        path = tmp_path / f"image_{number}.png"
        image.save(path)
        rows.append({"path": path.name, "label": label, "base_document_id": f"base_{number}", "split": split})
    manifest = tmp_path / "manifest.csv"
    write_rows(manifest, rows)
    return manifest, rows


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["path", "label", "base_document_id", "split"])
        writer.writeheader()
        writer.writerows(rows)


def test_explicit_disjoint_manifest_is_reproducible(tmp_path):
    manifest, _ = dataset_csv(tmp_path)
    records, report = validate_manifest(manifest)
    assert len(records) == 6 and report["base_documents"] == 6
    assert report["fingerprint"] == validate_manifest(manifest)[1]["fingerprint"]


def test_base_document_leakage_rejected(tmp_path):
    manifest, rows = dataset_csv(tmp_path)
    rows[2]["base_document_id"] = rows[0]["base_document_id"]
    write_rows(manifest, rows)
    with pytest.raises(ValueError, match="Base-document leakage"):
        validate_manifest(manifest)


def test_exact_content_cross_partition_leakage_rejected(tmp_path):
    manifest, rows = dataset_csv(tmp_path)
    (tmp_path / rows[2]["path"]).write_bytes((tmp_path / rows[0]["path"]).read_bytes())
    with pytest.raises(ValueError, match="Exact-image leakage"):
        validate_manifest(manifest)


def test_resaved_near_duplicate_cross_partition_rejected(tmp_path):
    manifest, rows = dataset_csv(tmp_path)
    with Image.open(tmp_path / rows[0]["path"]) as image:
        image.resize((200, 200)).save(tmp_path / rows[2]["path"], format="JPEG", quality=90)
    with pytest.raises(ValueError, match="Near-duplicate leakage"):
        validate_manifest(manifest)


def test_manifest_rejects_unrelated_external_paths(tmp_path):
    manifest, rows = dataset_csv(tmp_path)
    rows[0]["path"] = str(config.PROJECT_ROOT.parent / "unrelated.png")
    write_rows(manifest, rows)
    with pytest.raises(ValueError, match="inside the project"):
        validate_manifest(manifest)


def test_frozen_backbone_batchnorm_does_not_drift():
    import torch
    from torchvision.models import resnet18
    from model.train_resnet import set_training_mode

    model = resnet18(weights=None)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    set_training_mode(model, frozen_backbone=True)
    before = model.bn1.running_mean.clone()
    output = model(torch.rand(2, 3, 64, 64))
    output.sum().backward()
    assert torch.equal(before, model.bn1.running_mean)
    assert not model.bn1.training and model.fc.training
    assert model.fc.weight.grad is not None and model.conv1.weight.grad is None


def test_training_has_no_horizontal_flip_and_validation_no_random_augmentation():
    from model.dataset import image_transform

    training = [type(item).__name__ for item in image_transform(True).transforms]
    validation = [type(item).__name__ for item in image_transform(False).transforms]
    assert "RandomHorizontalFlip" not in training
    assert "RandomAffine" in training
    assert validation == ["Resize", "ToTensor", "Normalize"]


def test_synthetic_sanity_missing_portraits_reports_unavailable(tmp_path):
    from model.biometric_sanity import run_sanity

    report = run_sanity(tmp_path / "missing", tmp_path / "sanity")
    assert report["status"] == "Unavailable"
    assert report["pairs"] == [] and report["same_identity"]["mean"] is None
    assert "Not production biometric calibration" in report["scope"]


def test_training_checkpoint_evaluation_inference_round_trip(monkeypatch, tmp_path):
    """Pipeline smoke on random synthetic textures, never a research model."""
    import torch
    from torchvision.models import resnet18
    from model import train_resnet
    from model.evaluate_resnet import main as evaluate
    from detectors.document_fraud import inspect_document

    manifest, rows = dataset_csv(tmp_path)
    checkpoint = tmp_path / "synthetic_test_only.pt"
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", checkpoint)

    def untrained_smoke_model(*args, **kwargs):
        model = resnet18(weights=None)
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        return model

    monkeypatch.setattr(train_resnet, "create_model", untrained_smoke_model)
    assert train_resnet.main(["--manifest", str(manifest), "--epochs", "1", "--batch-size", "2", "--output", str(checkpoint)]) == 0
    stored = torch.load(checkpoint, weights_only=True)
    assert stored["class_to_idx"] == {"bona_fide": 0, "forged": 1}
    assert stored["manifest_fingerprint"] == validate_manifest(manifest)[1]["fingerprint"]
    assert evaluate(["--manifest", str(manifest), "--checkpoint", str(checkpoint), "--split", "test"]) == 0
    import json
    report = json.loads((config.OUTPUT_DIR / "document_test_metrics.json").read_text())
    assert report["metrics"]["count"] == 2
    assert sum(map(sum, report["metrics"]["confusion_matrix"])) == 2
    for kind in ("confusion_matrix_png", "roc_png"):
        with Image.open(report["artifacts"][kind]) as figure:
            assert figure.width >= 600 and figure.height >= 600
    with open(report["artifacts"]["predictions_csv"], newline="") as source:
        predictions = list(csv.DictReader(source))
    assert len(predictions) == 2
    assert {row["path"] for row in predictions} == {row["path"] for row in rows if row["split"] == "test"}
    result = inspect_document((tmp_path / rows[0]["path"]).read_bytes(), "document.png")
    if stored['quality_approved']:
        assert result["evidence"]["model_status"] == "Ready"
        assert 0 <= result["evidence"]["cnn_probability"] <= 1
    else:
        assert result['evidence']['model_status'] == 'Degraded'
        assert result['evidence']['cnn_probability'] is None
