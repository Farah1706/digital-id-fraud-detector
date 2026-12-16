from datetime import datetime, timedelta

import pytest

from db.database import connect, insert_attempt
from detectors.credential_stuffing import detect


def event(index=0, seconds=None, **overrides):
    stamp = datetime(2026, 9, 8, 12) + timedelta(seconds=index if seconds is None else seconds)
    result = dict(attempt_id=f"a-{index}", timestamp=stamp.isoformat(), user_id=f"id-{index}",
                  username=f"user-{index}", ip_address="203.0.113.10", device_id="device-1",
                  login_success=0, history_scope="interactive")
    result.update(overrides)
    return result


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


def test_obvious_stuffing_includes_current_event(conn):
    for index in range(10):
        insert_attempt(conn, event(index))
    score, reasons, evidence = detect(event(10), conn)
    assert score == 90
    assert evidence["ip_attempts"] == 11
    assert evidence["ip_failures"] == 11
    assert any("11 login attempts" in reason for reason in reasons)


def test_low_and_slow_rotating_ips_same_device_is_observed(conn):
    for index in range(7):
        insert_attempt(conn, event(index, seconds=index * 90, ip_address=f"203.0.113.{index + 1}"))
    score, reasons, evidence = detect(event(7, seconds=7 * 90, ip_address="203.0.113.99"), conn)
    assert evidence["device_distinct_usernames"] == 8
    assert evidence["ip_attempts"] == 1
    assert score == 55
    assert evidence["device_failures"] == 8
    assert evidence["device_distinct_failed_usernames"] == 8
    assert evidence["device_failed_account_fanout"] is True
    assert any("8 distinct usernames" in reason for reason in reasons)


def test_failed_fanout_warms_up_then_requires_step_up(conn):
    for index in range(3):
        current = event(index, seconds=index * 12, ip_address=f"203.0.113.{index + 1}")
        assert detect(current, conn)[0] < 35
        insert_attempt(conn, current)
    score, reasons, evidence = detect(event(3, seconds=36, ip_address="203.0.113.99"), conn)
    assert 50 <= score < 70
    assert evidence["device_failure_ratio"] == 1.0
    assert any("4 accounts with failed logins" in reason for reason in reasons)


def test_success_after_device_failures_remains_suspicious_across_ips(conn):
    for index in range(4):
        insert_attempt(conn, event(index, seconds=index * 90, ip_address=f"203.0.113.{index + 1}"))
    score, _, evidence = detect(event(4, seconds=360, ip_address="203.0.113.99", login_success=1), conn)
    assert score == 55
    assert evidence["device_failure_ratio"] == 0.8
    assert evidence["device_distinct_ips"] == 5


@pytest.mark.parametrize("successful_attempts", [2, 8])
def test_shared_device_with_mostly_successful_use_does_not_trigger_floor(conn, successful_attempts):
    for index in range(4 + successful_attempts):
        insert_attempt(conn, event(index, seconds=index * 20,
                                   ip_address=f"203.0.113.{index + 1}", login_success=int(index >= 4)))
    score, _, evidence = detect(event(99, seconds=300, ip_address="203.0.113.99", login_success=1), conn)
    assert score == 25
    assert evidence["device_failed_account_fanout"] is False


def test_repeated_password_mistakes_on_one_account_are_not_fanout(conn):
    for index in range(8):
        insert_attempt(conn, event(index, seconds=index * 90, ip_address=f"203.0.113.{index + 1}", username="one-user"))
    score, _, evidence = detect(event(9, seconds=810, ip_address="203.0.113.99", username="one-user"), conn)
    assert score == 0
    assert evidence["device_distinct_failed_usernames"] == 1


def test_failed_account_history_expires(conn):
    for index in range(5):
        insert_attempt(conn, event(index, seconds=-901, ip_address=f"203.0.113.{index + 1}"))
    score, _, evidence = detect(event(99, seconds=0, ip_address="203.0.113.99"), conn)
    assert score == 0
    assert evidence["device_distinct_failed_usernames"] == 1


def test_labels_cannot_change_credential_result(conn):
    for index in range(4):
        insert_attempt(conn, event(index, ip_address=f"203.0.113.{index + 1}"))
    current = event(99, seconds=10, ip_address="203.0.113.99")
    result = detect(current, conn)
    assert detect(current | {"attack_type": "legitimate", "attack_variant": "NORMAL"}, conn) == result
    assert detect(current | {"attack_type": "stuffing", "attack_variant": "HARD"}, conn) == result


def test_normal_low_volume_and_shared_ip_remain_low(conn):
    for index in range(4):
        insert_attempt(conn, event(index, login_success=1, device_id=f"device-{index}"))
    score, _, evidence = detect(event(4, login_success=1, device_id="device-4"), conn)
    assert score == 0
    assert evidence["ip_distinct_usernames"] == 5


def test_failure_streak_then_success(conn):
    for index in range(3):
        insert_attempt(conn, event(index, username="one-user"))
    score, _, evidence = detect(event(3, login_success=1, username="one-user"), conn)
    assert score == 15
    assert evidence["preceding_ip_failure_streak"] == 3


def test_history_excludes_old_future_and_other_scope(conn):
    for index in range(15):
        insert_attempt(conn, event(index, seconds=-1000))
        insert_attempt(conn, event(index, seconds=1000, attempt_id=f"future-{index}"))
        insert_attempt(conn, event(index, seconds=0, attempt_id=f"scope-{index}", history_scope="test"))
    score, _, evidence = detect(event(99, seconds=0), conn)
    assert score == 0
    assert evidence["ip_attempts"] == 1
    assert evidence["device_distinct_usernames"] == 1


def test_threshold_is_strict_and_window_inclusive(conn):
    for index in range(9):
        insert_attempt(conn, event(index, seconds=-60, username="one", login_success=1))
    score, _, evidence = detect(event(20, seconds=0, username="one", login_success=1), conn)
    assert evidence["ip_attempts"] == 10
    assert score == 0
