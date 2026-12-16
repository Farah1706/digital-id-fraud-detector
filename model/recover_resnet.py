"""Audited transfer learning with both-class validation selection, no test scoring."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import config
from model.dataset import CLASS_TO_IDX, DocumentDataset, project_path, validate_manifest
from model.train_resnet import create_model, score_loader, seed_everything, set_training_mode


def quality_gate(metrics):
    return (metrics['balanced_accuracy'] >= .55 and metrics['roc_auc'] >= .60
            and min(metrics['bona_fide_recall'], metrics['forged_recall']) >= .25)


def selection_key(metrics):
    return (quality_gate(metrics), metrics['balanced_accuracy'], metrics['roc_auc'],
            min(metrics['bona_fide_recall'], metrics['forged_recall']), -metrics['mean_loss'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', default='data/sidtd/grouped/manifest.csv')
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--size', type=int, default=320)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--output-dir', default='outputs/recovery/training')
    args = p.parse_args(argv)
    import torch
    seed_everything(config.TRAIN_SEED)
    out = project_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads((config.OUTPUT_DIR / 'recovery/audit.json').read_text())
    if audit['direct_source_overlap']:
        raise ValueError('Source provenance audit failed')
    records, partition = validate_manifest(args.manifest, check_near_duplicates=False)
    print('Audit passed; caching full resized train/validation documents in memory', flush=True)
    train_data = DocumentDataset(records, 'train', args.size, cache=True)
    val_data = DocumentDataset(records, 'validation', args.size, cache=True)
    generator = torch.Generator().manual_seed(config.TRAIN_SEED)
    train = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator)
    val = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size)
    model = create_model(False, True)
    count = partition['counts']['train']
    weights = torch.tensor([len(train_data)/(2*count[label]) for label in CLASS_TO_IDX])
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=.0003, weight_decay=.0001)
    history, best, checkpoint = [], None, None
    report = {'partition': partition, 'class_weights': weights.tolist(), 'loss': 'Weighted cross entropy',
              'selection': 'Quality gate: balanced accuracy >= .55, AUC >= .60, each recall >= .25. Then maximize balanced accuracy, AUC, minimum recall, negative loss.',
              'history': history, 'input_size': args.size, 'seed': config.TRAIN_SEED,
              'batch_norm': 'All BatchNorm running statistics frozen in both stages',
              'augmentation': 'Mild affine/color jitter; no horizontal flip',
              'final_test_used_for_training_or_selection': False,
              'scope': 'Grouped competition SIDTD split. Synthetic research data; no Emirates ID validation.'}
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        if epoch == 3:
            for parameter in model.layer4.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.AdamW([{'params': model.layer4.parameters(), 'lr': .0001},
                                           {'params': model.fc.parameters(), 'lr': .0003}], weight_decay=.0001)
        set_training_mode(model, frozen_backbone=epoch < 3)
        losses, targets_seen, predictions_seen = [], [], []
        for images, targets in train:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, targets, weight=weights)
            loss.backward()
            optimizer.step()
            losses.extend([loss.item()] * len(targets))
            targets_seen.extend(targets.tolist())
            predictions_seen.extend(logits.detach().argmax(1).tolist())
        metrics, labels, probabilities = score_loader(model, val)
        from sklearn.metrics import confusion_matrix
        item = {'epoch': epoch, 'stage': 'head' if epoch < 3 else 'layer4+head',
                'learning_rates': [group['lr'] for group in optimizer.param_groups],
                'train_loss': sum(losses)/len(losses), 'train_confusion_matrix': confusion_matrix(targets_seen, predictions_seen, labels=[0, 1]).tolist(),
                'validation': metrics, 'elapsed_seconds': time.perf_counter()-start}
        history.append(item)
        with (out / f'epoch_{epoch:02}_validation_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['path', 'true_label', 'forged_probability', 'prediction'])
            writer.writerows((r['path'], y, prob, int(prob >= .5)) for r, y, prob in zip(val_data.records, labels, probabilities))
        key = selection_key(metrics)
        if best is None or key > best:
            best = key
            checkpoint = {'format_version': 2, 'architecture': 'resnet18', 'class_to_idx': CLASS_TO_IDX,
                'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                'input_size': args.size, 'normalization': 'ImageNet', 'epoch': epoch,
                'training_seed': config.TRAIN_SEED, 'probability_threshold': .5,
                'manifest_fingerprint': partition['fingerprint'], 'validation_metrics': metrics,
                'initialization': 'ImageNet IMAGENET1K_V1', 'trainable_layers': item['stage'],
                'quality_approved': quality_gate(metrics), 'class_weights': weights.tolist(),
                'torch_version': str(torch.__version__)}
            torch.save(checkpoint, out / 'selected.pt')
        report['selected_epoch'] = checkpoint['epoch']
        report['quality_approved'] = checkpoint['quality_approved']
        (out / 'training.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(item), flush=True)
    os.environ.setdefault('MPLCONFIGDIR', str(config.CACHE_DIR / 'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    epochs = [h['epoch'] for h in history]
    axes[0].plot(epochs, [h['train_loss'] for h in history], label='Training (weighted)')
    axes[0].plot(epochs, [h['validation']['mean_loss'] for h in history], label='Validation (unweighted)')
    axes[0].set(title='Cross entropy', xlabel='Epoch'); axes[0].legend()
    for key in ('balanced_accuracy', 'roc_auc', 'bona_fide_recall', 'forged_recall'):
        axes[1].plot(epochs, [h['validation'][key] for h in history], label=key.replace('_', ' '))
    axes[1].set(title='Validation only', xlabel='Epoch', ylim=(0, 1)); axes[1].legend(fontsize=8)
    fig.savefig(out / 'learning_curves.png', dpi=160); plt.close(fig)
    if not checkpoint['quality_approved']:
        print('No checkpoint passed the predeclared validation gate. Test remains unscored.', flush=True)
        return 2
    torch.save(checkpoint, config.DOCUMENT_MODEL_PATH)
    frozen = {'checkpoint_sha256': hashlib.sha256(config.DOCUMENT_MODEL_PATH.read_bytes()).hexdigest(),
              'epoch': checkpoint['epoch'], 'partition_fingerprint': partition['fingerprint'],
              'threshold': .5, 'selection_frozen': True, 'test_evaluated': False}
    (out / 'selection_freeze.json').write_text(json.dumps(frozen, indent=2), encoding='utf-8')
    print('Validation-selected checkpoint integrated; final document test remains unscored.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
