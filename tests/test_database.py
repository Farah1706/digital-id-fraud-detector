import pytest

from db.database import clear_generated_data, connect, evidence_timeline, get_attempt, initialize, insert_attempt, list_attempts


def test_idempotent_initialization_and_reconnect_persistence(tmp_path):
    path = tmp_path / "audit.db"
    conn = connect(path)
    initialize(conn)
    insert_attempt(conn, dict(attempt_id="persist", timestamp="2026-09-08T12:00:00", reasons=["observed"],
                              evidence_json={"safe": True}, face_verdict="UNAVAILABLE"))
    conn.close()
    conn = connect(path)
    row = get_attempt(conn, "persist")
    assert row["reasons"] == ["observed"]
    assert row["evidence_json"] == {"safe": True}
    assert len(list_attempts(conn)) == 1
    conn.close()


def test_clear_generated_requires_confirmation_and_preserves_interactive():
    conn = connect(":memory:")
    for source in ("interactive", "demo", "replay"):
        insert_attempt(conn, dict(attempt_id=source, timestamp="2026-09-08T12:00:00", source=source))
    with pytest.raises(ValueError):
        clear_generated_data(conn)
    assert clear_generated_data(conn, confirmed=True) == 2
    assert [row["attempt_id"] for row in list_attempts(conn)] == ["interactive"]
    conn.close()


def test_clear_generated_protects_a_consumed_final_test():
    """A final test cannot be rerun, so its scored records must survive maintenance."""
    conn = connect(":memory:")
    conn.execute("""CREATE TABLE evaluation_runs (
        run_id TEXT PRIMARY KEY, split TEXT NOT NULL, created_utc TEXT NOT NULL,
        metadata_json TEXT NOT NULL, metrics_json TEXT NOT NULL, artifacts_json TEXT NOT NULL)""")
    conn.execute("INSERT INTO evaluation_runs VALUES ('final-test-abc','final-test','2026-09-10T00:00:00','{}','{}','{}')")
    for attempt, run in (("final-a", "final-test-abc"), ("final-b", "final-test-abc"),
                         ("validation-a", "validation-xyz"), ("scratch", None)):
        insert_attempt(conn, dict(attempt_id=attempt, timestamp="2026-09-08T12:00:00",
                                  source="replay", run_id=run))
    with pytest.raises(ValueError, match="frozen evidence"):
        clear_generated_data(conn, confirmed=True, run_id="final-test-abc")
    assert clear_generated_data(conn, confirmed=True) == 2
    assert sorted(row["attempt_id"] for row in list_attempts(conn)) == ["final-a", "final-b"]
    conn.close()


def test_timeline_is_bounded_scoped_and_excludes_truth():
    conn = connect(":memory:")
    for index in range(30):
        insert_attempt(conn, dict(attempt_id=f"a-{index:02}", timestamp=f"2026-09-08T12:00:{index:02}",
                                 ip_address="203.0.113.1", device_id="dev", username="fictional",
                                 attack_type="stuffing", history_scope="demo"))
    current = dict(attempt_id="current", timestamp="2026-09-08T12:00:31", history_scope="demo",
                   ip_address="203.0.113.1", device_id="dev")
    rows = evidence_timeline(conn, current, limit=1000)
    assert len(rows) == 10
    assert rows[-1]["relationship"] == "current attempt"
    assert all("attack_type" not in row for row in rows)
    assert len(evidence_timeline(conn, dict(current, history_scope="isolated"))) == 1
    conn.close()


def test_timeline_keeps_current_at_timestamp_tie_and_old_device_reuse():
    conn = connect(":memory:")
    for index in range(15):
        insert_attempt(conn, dict(attempt_id=f"z-{index:02}", timestamp="2026-09-08T12:00:00",
                                 ip_address="203.0.113.1", device_id="dev", user_id=f"other-{index}"))
    current = dict(attempt_id="a-current", timestamp="2026-09-08T12:00:00", user_id="current-user",
                   ip_address="203.0.113.1", device_id="dev")
    rows = evidence_timeline(conn, current)
    assert len(rows) == 10
    assert rows[-1]["attempt_id"] == "a-current"
    assert len(evidence_timeline(conn, current, limit=1)) == 1
    # Device identity reuse has an independent historical window from credential fan-out.
    future_current = dict(current, timestamp="2026-09-09T12:00:00", ip_address="203.0.113.99")
    rows = evidence_timeline(conn, future_current)
    assert len(rows) == 10
    assert all(row["relationship"] == "shared identity device" for row in rows[:-1])
    conn.close()


def test_timeline_is_causal_for_same_second_insertions():
    conn = connect(":memory:")
    insert_attempt(conn, dict(attempt_id="first", timestamp="2026-09-08T12:00:00",
                              history_scope="demo", ip_address="203.0.113.8",
                              device_id="device-first", user_id="user-first"))
    first = get_attempt(conn, "first")
    insert_attempt(conn, dict(attempt_id="later", timestamp="2026-09-08T12:00:00",
                              history_scope="demo", ip_address="203.0.113.8",
                              device_id="device-later", user_id="user-later"))
    timeline = evidence_timeline(conn, first)
    assert [row["attempt_id"] for row in timeline] == ["first"]
    conn.close()
