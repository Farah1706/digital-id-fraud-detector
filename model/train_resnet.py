"""Train an ImageNet ResNet-18 on a validated, explicitly grouped SIDTD CSV."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

import config
from model.dataset import CLASS_TO_IDX, DocumentDataset, project_path, validate_manifest


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config.TORCH_NUM_THREADS)
    torch.use_deterministic_algorithms(True, warn_only=True)


def set_training_mode(model, frozen_backbone=True):
    """Frozen BatchNorm statistics must not drift during head-only training."""
    if frozen_backbone:
        model.eval()
        model.fc.train()
    else:
        model.train()
        import torch
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()


def create_model(allow_download=False, frozen_backbone=True):
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    os.environ["TORCH_HOME"] = str(config.TORCH_HOME)
    torch.hub.set_dir(str(config.TORCH_HOME / "hub"))
    initial_path = config.TORCH_HOME / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
    if not initial_path.is_file() and not allow_download:
        raise ValueError("ImageNet weights are not cached. Run this command once with --allow-download while online, or place resnet18-f37072fd.pth in .cache/torch/hub/checkpoints.")
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if frozen_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    return model


def score_loader(model, loader):
    import torch
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

    labels, probabilities, losses = [], [], []
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            from model.document_views import logits_for_images
            logits = logits_for_images(model, images)
            losses.extend([float(torch.nn.functional.cross_entropy(logits, targets).item())] * len(targets))
            labels.extend(int(value) for value in targets.tolist())
            probabilities.extend(float(value) for value in logits.softmax(1)[:, 1].tolist())
    predictions = [int(value >= config.DOCUMENT_CLASSIFICATION_THRESHOLD) for value in probabilities]
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
    tn, fp = matrix[0]
    specificity = tn / (tn + fp) if tn + fp else 0.0
    result = {"count": len(labels), "precision": float(precision), "recall": float(recall), "f1": float(f1),
              "accuracy": float(accuracy_score(labels, predictions)), "confusion_matrix": matrix,
              "false_positive_rate": fp / (tn + fp) if tn + fp else 0.0,
              "roc_auc": float(roc_auc_score(labels, probabilities)) if len(set(labels)) == 2 else None,
              "mean_loss": float(np.mean(losses)), "probability_threshold": config.DOCUMENT_CLASSIFICATION_THRESHOLD}
    result.update(balanced_accuracy=(specificity + float(recall)) / 2,
                  bona_fide_recall=specificity, forged_recall=float(recall))
    return result, labels, probabilities


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/sidtd/manifest.csv")
    parser.add_argument("--validate-only", action="store_true", help="Check every image and all split leakage rules, without model training")
    parser.add_argument("--allow-download", action="store_true", help="Explicitly permit one-time ImageNet weight download into the project cache")
    parser.add_argument("--epochs", type=int, default=config.TRAIN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=config.TRAIN_LEARNING_RATE)
    parser.add_argument("--finetune-backbone", action="store_true", help="Train backbone too; default trains only the classifier head")
    parser.add_argument("--grouped-source-split", action="store_true", help="Use the audited SIDTD template competition split; source groups, exact hashes and labels remain checked while pHash is diagnostic only")
    parser.add_argument("--output", default=str(config.DOCUMENT_MODEL_PATH))
    args = parser.parse_args(argv)
    try:
        if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
            raise ValueError("Epochs, batch size and learning rate must be positive")
        records, partition_report = validate_manifest(args.manifest, check_near_duplicates=not args.grouped_source_split)
        output = project_path(args.output)
        if args.validate_only:
            print(json.dumps(partition_report, indent=2))
            return 0
        import torch

        seed_everything(config.TRAIN_SEED)
        model = create_model(args.allow_download, frozen_backbone=not args.finetune_backbone)
        train_loader = torch.utils.data.DataLoader(DocumentDataset(records, "train"), batch_size=args.batch_size,
            shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(config.TRAIN_SEED))
        validation_loader = torch.utils.data.DataLoader(DocumentDataset(records, "validation"), batch_size=args.batch_size, shuffle=False, num_workers=0)
        optimizer = torch.optim.Adam([parameter for parameter in model.parameters() if parameter.requires_grad], lr=args.learning_rate)
        best_key, history = None, []
        output.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, args.epochs + 1):
            set_training_mode(model, frozen_backbone=not args.finetune_backbone)
            for images, targets in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(images), targets)
                loss.backward()
                optimizer.step()
            metrics, _, _ = score_loader(model, validation_loader)
            history.append({"epoch": epoch, "validation": metrics})
            print(f"Epoch {epoch}/{args.epochs}: validation F1={metrics['f1']:.4f}, loss={metrics['mean_loss']:.4f}", flush=True)
            key = (min(metrics['bona_fide_recall'], metrics['forged_recall']) > 0,
                   metrics['balanced_accuracy'], metrics['roc_auc'], -metrics['mean_loss'])
            if best_key is None or key > best_key:
                best_key = key
                checkpoint = {"format_version": 1, "architecture": "resnet18", "class_to_idx": CLASS_TO_IDX,
                              "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                              "input_size": 224, "normalization": "ImageNet", "epoch": epoch,
                              "training_seed": config.TRAIN_SEED, "frozen_backbone": not args.finetune_backbone,
                              "probability_threshold": config.DOCUMENT_CLASSIFICATION_THRESHOLD,
                              "manifest_fingerprint": partition_report["fingerprint"], "validation_metrics": metrics,
                              "quality_approved": (metrics['balanced_accuracy'] >= .55 and metrics['roc_auc'] >= .60 and min(metrics['bona_fide_recall'], metrics['forged_recall']) >= .25),
                              "initialization": "ImageNet IMAGENET1K_V1", "torch_version": str(torch.__version__)}
                temporary = output.with_suffix(".writing")
                torch.save(checkpoint, temporary)
                temporary.replace(output)
        report = {"partition": partition_report, "history": history, "selection": "Both classes recalled, then validation balanced accuracy, ROC-AUC and loss",
                  "final_test_used_for_training_or_selection": False, "checkpoint": str(output),
                  "limitation": "SIDTD is synthetic research data; this does not validate Emirates ID or production accuracy"}
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (config.OUTPUT_DIR / "document_training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Selected checkpoint saved: {output}. Include this trained checkpoint in the submission repository.")
        print("Final test was not scored. Freeze settings, then run python -m model.evaluate_resnet --manifest data/sidtd/manifest.csv --split test")
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Training unavailable: {exc}\nThe application remains usable in metadata-only document mode.\n")


if __name__ == "__main__":
    raise SystemExit(main())
