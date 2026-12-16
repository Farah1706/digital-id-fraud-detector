"""Regenerate outputs/release_metrics.json from the artifacts actually on disk.

Reads the exported metrics of the newest validation run and of the frozen final
run and writes one summary, so the headline numbers always match the saved runs.

Usage::

    python -m evaluation.release_summary
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import config


def _latest(root: Path, prefix: str) -> Path | None:
    runs = sorted((p for p in root.glob(f"{prefix}-*") if (p / "metrics.json").is_file()),
                  key=lambda p: json.loads((p / "manifest.json").read_text(encoding="utf-8"))["created_utc"])
    return runs[-1] if runs else None


def _view(metrics: dict, key: str) -> dict:
    view = metrics.get(key, {})
    return {name: view.get(name) for name in
            ("precision", "recall", "f1", "false_positive_rate", "tp", "fp", "fn", "tn", "confusion_matrix")}


def summarize(run_dir: Path) -> dict:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    counts = metrics.get("counts", {})
    complete = metrics.get("legitimate_complete_verification") or {}
    sanity = metrics.get("biometric_synthetic_sanity", {})
    return {
        "run_id": manifest["run_id"], "split": manifest["split"], "seed": manifest.get("seed"),
        "created_utc": manifest.get("created_utc"), "face_required": manifest.get("face_required"),
        "events": manifest.get("processed_count"), "errors": manifest.get("error_count"),
        "document_source": manifest.get("document_source"),
        "snapshot_sha256": manifest.get("snapshot", {}).get("sha256"),
        "decisions": counts.get("decisions", {}),
        "operational_step_up_or_block": _view(metrics, "intervention"),
        "strict_block_only": _view(metrics, "strict_block"),
        "fraud_risk_only": _view(metrics, "risk_only_intervention"),
        "module_recall": {row["attack_type"]: row["recall"] for row in metrics.get("per_attack", [])},
        "module_detected": {row["attack_type"]: f"{row['detected']}/{row['support']}"
                            for row in metrics.get("per_attack", [])},
        "variant_recall": {f"{row['attack_type']}:{row['attack_variant']}": row["recall"]
                           for row in metrics.get("per_variant", []) if row.get("support")},
        "legitimate_complete_verification": complete,
        "documents_scored_by_classifier": metrics.get("document_cnn_inferences"),
        "same_identity_face_pairs": {k: v for k, v in sanity.get("same_identity", {}).items()
                                     if k != "similarities"},
        "different_identity_face_pairs": {k: v for k, v in sanity.get("different_identity", {}).items()
                                          if k != "similarities"},
        "latency_ms": metrics.get("latency", {}),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/release_metrics.json")
    args = parser.parse_args(argv)
    root = config.OUTPUT_DIR
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "fixture_package": str(config.RELEASE_FIXTURE_DIR.name),
        "note": ("Read straight from the exported run artifacts. Regenerate with "
                 "python -m evaluation.release_summary after any accepted run."),
    }
    for label, prefix in (("validation", "validation"), ("final", "final-test")):
        run_dir = _latest(root, prefix)
        payload[label] = summarize(run_dir) if run_dir else None
    frozen = root / "frozen_config.json"
    if frozen.is_file():
        snapshot = json.loads(frozen.read_text(encoding="utf-8"))
        payload["frozen_configuration"] = {"run_id": snapshot.get("run_id"),
                                           "frozen_utc": snapshot.get("frozen_utc"),
                                           "sha256": snapshot.get("snapshot", {}).get("sha256")}
    ledger = root / "final_seed_ledger.json"
    if ledger.is_file():
        payload["final_seed_ledger"] = json.loads(ledger.read_text(encoding="utf-8"))
    target = (config.PROJECT_ROOT / args.output).resolve()
    if not target.is_relative_to(config.PROJECT_ROOT):
        raise ValueError("Summary must stay inside the project")
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
