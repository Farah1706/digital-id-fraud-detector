from evaluation.metrics import evaluate


def test_operating_views_remain_distinct():
    rows = [
        {"attack_type": "legitimate", "decision": "ALLOW", "total_risk": 0, "processing_ms": 10},
        {"attack_type": "legitimate", "decision": "STEP-UP", "total_risk": 0, "face_required": True, "face_verdict": "UNAVAILABLE", "processing_ms": 20},
        {"attack_type": "stuffing", "attack_variant": "EASY", "decision": "BLOCK", "total_risk": 90, "credential_score": 90, "processing_ms": 30},
        {"attack_type": "synthetic", "attack_variant": "HARD", "decision": "STEP-UP", "total_risk": 55, "synthetic_score": 55, "processing_ms": 40},
        {"attack_type": "forged", "attack_variant": "HARD", "decision": "ALLOW", "total_risk": 20, "document_score": 20, "processing_ms": 50},
    ]
    result = evaluate(rows)
    assert result["strict_block"]["confusion_matrix"] == [[2, 0], [2, 1]]
    assert result["intervention"]["confusion_matrix"] == [[1, 1], [1, 2]]
    assert result["risk_only_intervention"]["confusion_matrix"] == [[2, 0], [1, 2]]
    assert result["strict_block"]["precision"] == 1.0
    assert result["strict_block"]["recall"] == 1 / 3
    assert result["intervention"]["false_positive_rate"] == 0.5
    assert result["counts"]["face_required_unavailable"] == 1
    assert result["per_attack"][2]["recall"] == 0
    assert result["latency"]["median_ms"] == 30


def test_empty_and_unlabelled_metrics_are_well_defined():
    result = evaluate([])
    assert result["strict_block"]["f1"] == 0
    assert result["latency"]["p95_ms"] == 0
    result = evaluate([{"decision": "BLOCK", "processing_ms": 8}])
    assert result["counts"]["unlabelled"] == 1
    assert result["strict_block"]["support"] == 0


def test_module_recall_does_not_credit_biometric_policy():
    result = evaluate([{"attack_type": "forged", "attack_variant": "EASY", "document_score": 20,
                        "total_risk": 20, "decision": "STEP-UP", "face_required": True, "face_verdict": "UNAVAILABLE"}])
    assert result["intervention"]["recall"] == 1
    assert result["risk_only_intervention"]["recall"] == 0
    assert result["per_attack"][2]["recall"] == 0


def test_fractional_risk_boundary_matches_fusion_decision():
    rows = [{"attack_type": "forged", "total_risk": risk, "decision": "STEP-UP"}
            for risk in (34.0, 34.5, 35.0)]
    result = evaluate(rows)
    assert result["risk_only_intervention"]["tp"] == 1
    assert result["risk_only_intervention"]["fn"] == 2


# ------------------------------------------------- binomial confidence bounds
def test_wilson_interval_matches_published_values():
    """Checked against the standard Wilson score interval, not re-derived here."""
    from evaluation.metrics import wilson_interval

    low, high = wilson_interval(5, 10)
    assert round(low, 4) == 0.2366 and round(high, 4) == 0.7634
    low, high = wilson_interval(1, 2)
    assert round(low, 4) == 0.0945 and round(high, 4) == 0.9055


def test_wilson_interval_keeps_width_at_the_boundaries():
    """The normal approximation collapses to zero width at 0/n and n/n.

    Every headline figure in this release sits on a boundary, so an interval
    that reported certainty there would be worse than reporting nothing.
    """
    from evaluation.metrics import wilson_interval

    low, high = wilson_interval(0, 160)
    assert low == 0.0
    assert 0.0 < high < 0.05

    low, high = wilson_interval(84, 84)
    assert high == 1.0
    assert 0.9 < low < 1.0

    # A single observation must not look precise.
    low, high = wilson_interval(0, 1)
    assert low == 0.0 and high > 0.7


def test_wilson_interval_brackets_the_point_estimate():
    from evaluation.metrics import wilson_interval

    for successes, total in ((0, 5), (1, 5), (3, 7), (19, 25), (44, 95), (160, 160)):
        low, high = wilson_interval(successes, total)
        assert 0.0 <= low <= successes / total <= high <= 1.0, (successes, total)
        assert high > low


def test_wilson_interval_rejects_impossible_input_and_survives_an_empty_cohort():
    import pytest as _pytest
    from evaluation.metrics import wilson_interval

    assert wilson_interval(0, 0) == (0.0, 1.0)
    with _pytest.raises(ValueError):
        wilson_interval(5, 3)
    with _pytest.raises(ValueError):
        wilson_interval(-1, 10)
    with _pytest.raises(ValueError):
        wilson_interval(1, 10, confidence=0.5)


def test_wilson_interval_on_the_retained_final_counts():
    """Bind the reported intervals to the counts actually stored on disk."""
    import json

    import config

    from evaluation.metrics import wilson_interval

    final = next(p for p in config.OUTPUT_DIR.glob("final-test-*/metrics.json"))
    view = json.loads(final.read_text(encoding="utf-8"))["intervention"]
    tp, fp, fn, tn = (int(view[k]) for k in ("tp", "fp", "fn", "tn"))

    precision_low, precision_high = wilson_interval(tp, tp + fp)
    recall_low, recall_high = wilson_interval(tp, tp + fn)
    fpr_low, fpr_high = wilson_interval(fp, fp + tn)

    assert precision_low <= view["precision"] <= precision_high
    assert recall_low <= view["recall"] <= recall_high
    assert fpr_low <= view["false_positive_rate"] <= fpr_high
    # 100% precision on 84 interventions is not certainty, and the interval says so.
    assert precision_low < 1.0
    assert fpr_high > 0.0
