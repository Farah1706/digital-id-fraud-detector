import pytest

from db.database import connect, insert_attempt
from detectors.synthetic_identity import detect


def event(**changes):
    result = dict(attempt_id="current", timestamp="2026-09-08T12:00:00", user_id="user-one", username="one",
                  dob="1996-01-01", declared_age=30, issue_date="2021-01-01", expiry_date="2031-01-01",
                  phone="+971500000001", device_id="DEV-one", history_scope="interactive")
    result.update(changes)
    return result


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


def test_unique_consistent_identity_low(conn):
    assert detect(event(), conn)[0] == 0


def test_dob_contradiction_uses_attempt_date(conn):
    score, reasons, evidence = detect(event(declared_age=48), conn)
    assert score == 35
    assert evidence["derived_age"] == 30
    assert "48" in reasons[0] and "30" in reasons[0]


@pytest.mark.parametrize("changes", [
    {"issue_date": "2028-01-01"}, {"expiry_date": "2019-01-01"},
    {"issue_date": "1990-01-01"}, {"dob": "2027-01-01", "declared_age": None},
])
def test_impossible_dates_are_one_module_signal(conn, changes):
    score, _, evidence = detect(event(**changes), conn)
    assert score == 40
    assert evidence["date_issues"]


def test_exact_document_reuse_across_distinct_user_ids(conn):
    insert_attempt(conn, event(attempt_id="previous", user_id="another-id", document_sha256="a" * 64))
    score, reasons, evidence = detect(event(document_sha256="a" * 64), conn)
    assert score == 90
    assert evidence["exact_document_matches"][0]["user_id"] == "another-id"
    assert any("not proof of forgery" in reason for reason in reasons)


def test_same_identity_different_usernames_is_not_reuse(conn):
    for index in range(8):
        insert_attempt(conn, event(attempt_id=str(index), username=f"alias-{index}", document_sha256="a" * 64))
    score, _, evidence = detect(event(document_sha256="a" * 64), conn)
    assert score == 0
    assert evidence["phone_identity_count"] == 1
    assert evidence["device_identity_count"] == 1


def test_phone_device_counts_use_distinct_user_id(conn):
    for index in range(5):
        insert_attempt(conn, event(attempt_id=str(index), user_id=f"other-{index}", username="same-name"))
    score, _, evidence = detect(event(), conn)
    assert score == 55
    assert evidence["phone_identity_count"] == 6
    assert evidence["device_identity_count"] == 6


def test_near_hash_reuse_is_audit_only_after_corpus_collision_check(conn):
    insert_attempt(conn, event(attempt_id="prior", user_id="other", document_phash="0000000000000001"))
    score, _, evidence = detect(event(document_phash="0000000000000000"), conn)
    assert score == 0
    assert evidence["near_document_matches"] == []
    assert detect(event(document_phash="0000000000000000", history_scope="separate"), conn)[0] == 0
    assert detect(event(document_phash="0000000000000000", timestamp="2026-09-07T12:00:00"), conn)[0] == 0


def test_demographic_values_do_not_affect_risk(conn):
    baseline = detect(event(), conn)
    changed = detect(event(nationality="fictional-value", emirate="fictional-emirate"), conn)
    assert baseline == changed
