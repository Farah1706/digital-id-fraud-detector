import pytest

from detectors.risk_engine import apply_decision_policy, fuse


@pytest.mark.parametrize("scores,expected", [
    ((90, 0, 0, 0), (90, "BLOCK")),
    ((50, 55, 0, 0), (65, "STEP-UP")),
    ((50, 55, 60, 0), (75, "BLOCK")),
    ((99, 99, 99, 99), (100, "BLOCK")),
    ((34, 0, 0, 0), (34, "ALLOW")),
    ((35, 0, 0, 0), (35, "STEP-UP")),
    ((69, 0, 0, 0), (69, "STEP-UP")),
    ((70, 0, 0, 0), (70, "BLOCK")),
    ((34.99, 0, 0, 0), (34.99, "ALLOW")),
    ((69.99, 0, 0, 0), (69.99, "STEP-UP")),
])
def test_fusion_and_boundaries(scores, expected):
    assert fuse(*scores) == expected


@pytest.mark.parametrize("invalid", [-1, 101, float("nan"), float("inf"), None, "bad"])
def test_invalid_module_scores_rejected(invalid):
    with pytest.raises(ValueError):
        fuse(invalid, 0, 0, 0)


def test_unavailable_face_changes_only_operational_decision():
    risk, risk_decision = fuse(0, 0, 0, 0)
    decision, reasons = apply_decision_policy(risk_decision, face_verdict="UNAVAILABLE")
    assert risk == 0 and risk_decision == "ALLOW"
    assert decision == "STEP-UP"
    assert reasons == ["Face verification unavailable — manual or additional verification required"]


def test_policy_never_weakens_block_and_demo_can_allow():
    assert apply_decision_policy("BLOCK", face_verdict="UNAVAILABLE")[0] == "BLOCK"
    assert apply_decision_policy("ALLOW", face_required=False)[0] == "ALLOW"
    assert apply_decision_policy("ALLOW", face_verdict="MATCH")[0] == "ALLOW"
    assert apply_decision_policy("ALLOW", face_verdict="MATCH", document_available=False)[0] == "STEP-UP"
