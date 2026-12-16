"""Separate denial, intervention and fraud-risk evaluation operating views."""

from __future__ import annotations

import math
import statistics
from collections import Counter

import config
from evaluation.credential_report import summarize_credential


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion.

    Wilson is used rather than the normal approximation because every headline
    figure in this evaluation sits at or near a boundary: precision is 84/84 and
    the legitimate false-positive rate is 0/160. The normal approximation gives
    a zero-width interval at those points, which would overstate certainty from
    a cohort of this size. Wilson stays inside [0, 1] and keeps a real width.
    """
    successes, total = int(successes), int(total)
    if total <= 0:
        return (0.0, 1.0)
    if not 0 <= successes <= total:
        raise ValueError("successes must lie between 0 and total")
    # Two-sided normal quantile; 0.95 is the only level this release reports.
    z = {0.90: 1.6448536269514722, 0.95: 1.959963984540054,
         0.99: 2.5758293035489004}.get(round(float(confidence), 4))
    if z is None:
        raise ValueError("confidence must be one of 0.90, 0.95, 0.99")
    proportion = successes / total
    denominator = 1.0 + (z * z) / total
    centre = (proportion + (z * z) / (2 * total)) / denominator
    margin = (z / denominator) * math.sqrt(
        proportion * (1.0 - proportion) / total + (z * z) / (4.0 * total * total))
    low, high = centre - margin, centre + margin
    # At the boundaries the closed form is exactly 0 or 1; floating point lands
    # an epsilon short, which would read as a suspiciously precise 0.9999999.
    low = 0.0 if successes == 0 else max(0.0, low)
    high = 1.0 if successes == total else min(1.0, high)
    return (low, high)


def _binary(actual: list[bool], predicted: list[bool]) -> dict:
    tp = sum(a and p for a, p in zip(actual, predicted))
    fp = sum(not a and p for a, p in zip(actual, predicted))
    fn = sum(a and not p for a, p in zip(actual, predicted))
    tn = sum(not a and not p for a, p in zip(actual, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "confusion_labels": {"rows": ["legitimate", "fraud"], "columns": ["negative", "positive"]},
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "support": len(actual),
    }


def _number(value, default=0.0) -> float:
    try:
        val = float(value)
        return val if math.isfinite(val) else default
    except (TypeError, ValueError):
        return default


def evaluate(rows: list[dict]) -> dict:
    """Only known labelled rows enter detection metrics; latency uses all rows."""
    labelled = [r for r in rows if r.get("attack_type") in {"legitimate", "stuffing", "synthetic", "forged", "biometric"}]
    actual = [r["attack_type"] != "legitimate" for r in labelled]
    strict = _binary(actual, [r.get("decision") == "BLOCK" for r in labelled])
    intervention = _binary(actual, [r.get("decision") in {"STEP-UP", "BLOCK"} for r in labelled])
    risk_diagnostic = _binary(actual, [
        r["risk_decision"] in {"STEP-UP", "BLOCK"} if r.get("risk_decision") in {"ALLOW", "STEP-UP", "BLOCK"}
        else _number(r.get("total_risk")) >= config.ALLOW_MAX + 1 for r in labelled
    ])
    strict["label"] = "Strict intervention metric — BLOCK only"
    intervention["label"] = "Operational intervention metric — STEP-UP + BLOCK"
    risk_diagnostic["label"] = "Fraud-risk-only diagnostic — excludes verification-completeness floor"
    module = {"stuffing": "credential_score", "synthetic": "synthetic_score", "forged": "document_score", "biometric": "biometric_score"}
    threshold = config.MODULE_SUSPICIOUS_THRESHOLD
    per_attack, per_variant = [], []
    for attack, field in module.items():
        relevant = [r for r in labelled if r["attack_type"] == attack]
        detected = sum(_number(r.get(field)) >= threshold for r in relevant)
        per_attack.append({"attack_type": attack, "module": field, "threshold": threshold,
                           "support": len(relevant), "detected": detected,
                           "recall": detected / len(relevant) if relevant else 0.0})
        for variant in ("EASY", "HARD"):
            selected = [r for r in relevant if r.get("attack_variant") == variant]
            found = sum(_number(r.get(field)) >= threshold for r in selected)
            per_variant.append({"attack_type": attack, "attack_variant": variant, "module": field,
                                "support": len(selected), "detected": found,
                                "recall": found / len(selected) if selected else 0.0})
    timings = sorted(_number(r.get("processing_ms")) for r in rows)
    percentile = timings[max(0, math.ceil(0.95 * len(timings)) - 1)] if timings else 0.0
    unavailable = sum(bool(r.get("face_required", True)) and r.get("face_verdict") == "UNAVAILABLE" for r in labelled)
    notes = [
        "Simulated scenario metrics are not production or UAE-specific validation.",
        "A reused genuine mock document is labelled synthetic identity reuse, never forgery.",
        "Metadata-only document checks cannot reliably detect visual tampering; absent ML may cause low forged recall.",
        "Credential correlation needs observed history; early campaign events and attacks rotating both devices and IPs may remain undetected.",
        "Latency includes first-use model initialization if any; batch mean is not a production SLA.",
    ]
    if unavailable:
        notes.append(f"{unavailable} labelled attempts require face verification but have UNAVAILABLE results. Completeness STEP-UP decisions increase operational intervention/FPR without adding fraud risk; use the separately labelled fraud-risk diagnostic for interpretation.")
    complete_legit = [r for r in labelled if r['attack_type'] == 'legitimate' and r.get('face_verdict') != 'UNAVAILABLE' and r.get('face_verdict')]
    sanity = {}
    for name, kind, expected in [('same_identity', 'legitimate', 'MATCH'), ('different_identity', 'biometric', 'MISMATCH')]:
        selected = [r for r in labelled if r['attack_type'] == kind]
        available = [r for r in selected if r.get('face_similarity') is not None]
        sanity[name] = {'support': len(selected), 'available': len(available),
            'correct': sum(r.get('face_verdict') == expected for r in selected),
            'verdicts': dict(Counter(r.get('face_verdict', 'UNAVAILABLE') for r in selected)),
            'similarities': [r['face_similarity'] for r in available]}
    return {
        'biometric_synthetic_sanity': sanity,
        'legitimate_complete_verification': {'support': len(complete_legit),
            'false_positives': sum(r['decision'] != 'ALLOW' for r in complete_legit),
            'operational_fpr': sum(r['decision'] != 'ALLOW' for r in complete_legit)/len(complete_legit) if complete_legit else None},
        'document_cnn_inferences': sum(r.get('evidence', r.get('evidence_json', {})).get('document', {}).get('cnn_probability') is not None for r in rows),
        "strict_block": strict, "intervention": intervention, "risk_only_intervention": risk_diagnostic,
        "per_attack": per_attack, "per_variant": per_variant,
        "credential": summarize_credential(labelled, threshold),
        "latency": {"mean_ms": statistics.mean(timings) if timings else 0.0,
                    "median_ms": statistics.median(timings) if timings else 0.0, "p95_ms": percentile,
                    "samples": len(timings)},
        "counts": {"total": len(rows), "labelled": len(labelled), "unlabelled": len(rows) - len(labelled),
                   "fraud": sum(actual), "legitimate": len(actual) - sum(actual),
                   "fraud_rate": sum(actual) / len(actual) if actual else 0.0,
                   "decisions": dict(Counter(r.get("decision", "UNKNOWN") for r in rows)),
                   "face_required_unavailable": unavailable},
        "notes": notes,
    }


compute_metrics = evaluate
