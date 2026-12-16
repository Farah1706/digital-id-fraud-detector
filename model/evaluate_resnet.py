"""Evaluate the frozen document checkpoint on a separate explicit partition."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os

import config
from model.dataset import CLASS_TO_IDX, DocumentDataset, project_path, validate_manifest
from model.train_resnet import score_loader, seed_everything


def save_evaluation_artifacts(report, records, labels, probabilities, output_dir):
    """Export measured predictions and publication-style confusion/ROC figures."""
    output_dir = project_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(config.PROJECT_ROOT / ".cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_curve

    split = report["split"]
    selected = [row for row in records if row["split"] == split]
    if not len(selected) == len(labels) == len(probabilities):
        raise ValueError("Prediction count does not match the evaluated partition")
    prefix = f"document_{split}"
    predictions_path = output_dir / f"{prefix}_predictions.csv"
    with predictions_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["path", "base_document_id", "true_label", "forged_probability", "predicted_label"])
        for row, label, probability in zip(selected, labels, probabilities):
            writer.writerow([row["path"], row["base_document_id"], label, probability,
                             int(probability >= report["metrics"]["probability_threshold"])])
    fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
    ConfusionMatrixDisplay(np.asarray(report["metrics"]["confusion_matrix"]), display_labels=["Bona fide", "Forged"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"SIDTD {split} · confusion matrix")
    matrix_path = output_dir / f"{prefix}_confusion_matrix.png"
    fig.savefig(matrix_path, dpi=160)
    plt.close(fig)
    artifacts = {"predictions_csv": str(predictions_path), "confusion_matrix_png": str(matrix_path)}
    if len(set(labels)) == 2:
        fpr, tpr, thresholds = roc_curve(labels, probabilities)
        curve_path = output_dir / f"{prefix}_roc.csv"
        with curve_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["false_positive_rate", "true_positive_rate", "threshold"])
            writer.writerows(zip(fpr, tpr, thresholds))
        fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
        RocCurveDisplay.from_predictions(labels, probabilities, ax=ax, color="#246c73", name="Forged class")
        ax.plot([0, 1], [0, 1], "--", color="#87939b", linewidth=1)
        ax.set_title(f"SIDTD {split} · ROC")
        roc_path = output_dir / f"{prefix}_roc.png"
        fig.savefig(roc_path, dpi=160)
        plt.close(fig)
        artifacts.update(roc_csv=str(curve_path), roc_png=str(roc_path))
    return artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/sidtd/manifest.csv")
    parser.add_argument("--checkpoint", default=str(config.DOCUMENT_MODEL_PATH))
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH_SIZE)
    parser.add_argument("--grouped-source-split", action="store_true", help="Use the audited SIDTD template competition split; pHash remains diagnostic only")
    args = parser.parse_args(argv)
    try:
        if args.batch_size < 1:
            raise ValueError("Batch size must be positive")
        records, partition_report = validate_manifest(args.manifest, check_near_duplicates=not args.grouped_source_split)
        checkpoint_path = project_path(args.checkpoint)
        if not checkpoint_path.is_file():
            raise ValueError(f"Trained checkpoint missing: {checkpoint_path}")
        import torch
        from torchvision.models import resnet18

        seed_everything(config.TEST_SEED)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != "resnet18" or checkpoint.get("class_to_idx") != CLASS_TO_IDX:
            raise ValueError("Checkpoint architecture or class mapping is incompatible")
        if checkpoint.get("manifest_fingerprint") != partition_report["fingerprint"]:
            raise ValueError("Dataset manifest/content differs from the training partition fingerprint")
        if checkpoint.get("probability_threshold", config.DOCUMENT_CLASSIFICATION_THRESHOLD) != config.DOCUMENT_CLASSIFICATION_THRESHOLD:
            raise ValueError("Classification threshold changed after training; evaluate using the frozen checkpoint threshold")
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        loader = torch.utils.data.DataLoader(DocumentDataset(records, args.split, input_size=checkpoint.get('input_size', 224), input_sampling=checkpoint.get('input_sampling', 'whole_image')), batch_size=args.batch_size, shuffle=False, num_workers=0)
        metrics, labels, probabilities = score_loader(model, loader)
        report = {"split": args.split, "metrics": metrics, "checkpoint_epoch": checkpoint.get("epoch"),
                  "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                  "partition": partition_report, "threshold_provisional": True,
                  "warning": "Do not tune using final-test results. SIDTD is synthetic research data and does not validate performance on Emirates ID."}
        report["artifacts"] = save_evaluation_artifacts(report, records, labels, probabilities, config.OUTPUT_DIR)
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        report_path = config.OUTPUT_DIR / f"document_{args.split}_metrics.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"Saved {report_path}")
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Evaluation unavailable: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
