from evaluation.credential_report import summarize_credential


def test_credential_precision_includes_other_attacks_but_fpr_is_legitimate_only():
    rows = [
        {"attack_type": "stuffing", "attack_variant": "EASY", "credential_score": 55},
        {"attack_type": "stuffing", "attack_variant": "HARD", "credential_score": 25},
        {"attack_type": "synthetic", "credential_score": 50},
        {"attack_type": "legitimate", "credential_score": 0},
        {"attack_type": "legitimate", "credential_score": 55},
        {"attack_type": None, "credential_score": 100},
    ]
    result = summarize_credential(rows)
    assert result["recall"] == 0.5
    assert result["precision"] == 1 / 3
    assert result["legitimate_false_positive_rate"] == 0.5
    assert result["variants"]["easy"]["recall"] == 1
    assert result["variants"]["hard"]["recall"] == 0


def test_credential_metrics_empty():
    result = summarize_credential([])
    assert result["precision"] == result["recall"] == result["legitimate_false_positive_rate"] == 0
