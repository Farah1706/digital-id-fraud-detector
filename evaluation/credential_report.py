"""Report persisted credential scores; labels are used only after detection."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import config


def summarize_credential(rows: list[dict], threshold: float | None = None) -> dict:
    threshold = config.MODULE_SUSPICIOUS_THRESHOLD if threshold is None else threshold
    labelled = [row for row in rows if row.get("attack_type") in {"legitimate", "stuffing", "synthetic", "forged", "biometric"}]
    attacks = [row for row in labelled if row["attack_type"] == "stuffing"]
    positives = [row for row in labelled if float(row.get("credential_score", 0)) >= threshold]
    tp = sum(row["attack_type"] == "stuffing" for row in positives)
    fp = len(positives) - tp
    legitimate = [row for row in labelled if row["attack_type"] == "legitimate"]
    legit_fp = sum(float(row.get("credential_score", 0)) >= threshold for row in legitimate)
    variants = {}
    for variant in ("EASY", "HARD"):
        selected = [row for row in attacks if row.get("attack_variant") == variant]
        detected = sum(float(row.get("credential_score", 0)) >= threshold for row in selected)
        variants[variant.lower()] = {"support": len(selected), "detected": detected,
                                    "recall": detected / len(selected) if selected else 0.0}
    return {
        "threshold": threshold, "support": len(attacks), "detected": tp,
        "recall": tp / len(attacks) if attacks else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "false_positives": fp, "precision_negative_classes": ["legitimate", "synthetic", "forged"],
        "legitimate_support": len(legitimate), "legitimate_false_positives": legit_fp,
        "legitimate_false_positive_rate": legit_fp / len(legitimate) if legitimate else 0.0,
        "variants": variants,
    }


def _diagnostic_events(rows: list[dict], threshold: float, window: int) -> list[dict]:
    previous, result = [], []
    for row in sorted(rows, key=lambda item: (item["timestamp"], item["attempt_id"])):
        now = datetime.fromisoformat(row["timestamp"])
        observed = [old for old in previous + [row]
                    if old.get("device_id") == row.get("device_id")
                    and old.get("history_scope") == row.get("history_scope")
                    and now - timedelta(seconds=window) <= datetime.fromisoformat(old["timestamp"]) <= now]
        previous.append(row)
        if row.get("attack_type") != "stuffing":
            continue
        known = [old for old in observed if old.get("login_success") in (0, 1)]
        failed = [old for old in known if old.get("login_success") == 0]
        failed_accounts = len({old["username"] for old in failed if old.get("username")})
        evidence = row.get("evidence_json", row.get("evidence", {}))
        if isinstance(evidence, str):
            evidence = json.loads(evidence)
        credential = evidence.get("credential", {})
        detected = float(row.get("credential_score", 0)) >= threshold
        pattern = "detected"
        if not detected:
            pattern = {"EASY": "early events in high-volume burst",
                       "HARD": "rotating-IP low-and-slow"}.get(row.get("attack_variant"), "other")
        result.append({
            "attempt_id": row["attempt_id"], "timestamp": row["timestamp"],
            "attack_variant": row.get("attack_variant"), "credential_score": row["credential_score"],
            "detected": detected, "pattern": pattern,
            "history_explanation": ("insufficient distinct failed-account history (fewer than four)"
                                    if not detected and failed_accounts < 4 else
                                    "multiple failed accounts observed but persisted score below module threshold"
                                    if not detected else "credential evidence meets module threshold"),
            "ip_attempts": credential.get("ip_attempts"), "ip_failures": credential.get("ip_failures"),
            "ip_distinct_usernames": credential.get("ip_distinct_usernames"),
            "device_distinct_usernames": credential.get("device_distinct_usernames"),
            "device_failures": len(failed), "device_distinct_failed_usernames": failed_accounts,
            "device_failure_ratio": len(failed) / len(known) if known else 0.0,
            "device_distinct_ips": len({old["ip_address"] for old in observed if old.get("ip_address")}),
        })
    return result


def save_credential_report(run: dict, output: Path, *, compare_report: Path | None = None) -> dict:
    output = output.resolve()
    if not output.is_relative_to(config.PROJECT_ROOT):
        raise ValueError("Reports must remain inside the project")
    output.mkdir(parents=True, exist_ok=True)
    settings = run["metadata"]["snapshot"]["configuration"]
    threshold = settings["MODULE_SUSPICIOUS_THRESHOLD"]
    events = _diagnostic_events(run["rows"], threshold, settings["DEVICE_WINDOW_SECONDS"])
    report = {
        "run_id": run["run_id"], "split": run["metadata"]["split"],
        "input_sha256": run["metadata"]["input_sha256"],
        "configuration_sha256": run["metadata"]["snapshot"]["sha256"],
        "metrics": summarize_credential(run["rows"], threshold),
        "missed_patterns": dict(Counter(event["pattern"] for event in events if not event["detected"])),
        "missed_history_explanations": dict(Counter(event["history_explanation"] for event in events if not event["detected"])),
        "settings": {name: value for name, value in settings.items()
                     if name.startswith(("CRED_", "IP_", "DEVICE_USERNAME", "DEVICE_WINDOW", "FAILURE_STREAK"))},
        "notes": [
            "Metrics use persisted module scores, not final decisions or unavailable-face policy floors.",
            "Precision treats synthetic and forged events as non-stuffing negatives; legitimate FPR uses legitimate events only.",
            "Attack labels classify evaluation results only; no labels enter detection.",
            "Only past/current observations contribute to the explanatory device counts; scores are never recomputed here.",
            "This small seeded replay has limited legitimate diversity. Its FPR is not a production false-positive estimate.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if events:
        with (output / "credential_events.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(events[0]))
            writer.writeheader()
            writer.writerows(events)
    if compare_report:
        compare_report = compare_report.resolve()
        if not compare_report.is_relative_to(config.PROJECT_ROOT):
            raise ValueError("Comparison report must be inside the project")
        before = json.loads(compare_report.read_text(encoding="utf-8"))
        if before["split"] != "validation" or report["split"] != "validation":
            raise ValueError("Tuning comparisons accept validation runs only")
        if before["input_sha256"] != report["input_sha256"]:
            raise ValueError("Before/after comparisons require identical replay inputs")
        comparison = {"before": before, "after": report, "tuning_split": "validation",
                      "selection_reason": "Keep existing additive weights. Add a 55-point floor for at least four distinct failed accounts on one device with >=75% observed failures over 15 minutes. The compound signal is below BLOCK and does not trigger for successful shared-device use or repeated errors on one account.",
                      "remaining_limitations": "First three events of each campaign lack sufficient observed account-failure history. Rotating both devices and IPs can evade this device-correlated signal. No IP reputation or external intelligence was added."}
        (output / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--compare-report")
    args = parser.parse_args(argv)
    database = Path(args.database).resolve()
    if not database.is_relative_to(config.PROJECT_ROOT):
        parser.error("Database must be inside the project")
    from db.database import connect
    from evaluation.replay import load_saved_run
    conn = connect(database)
    try:
        report = save_credential_report(load_saved_run(conn, args.run_id), Path(args.output_dir),
                                        compare_report=Path(args.compare_report) if args.compare_report else None)
        print(json.dumps(report, indent=2))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
