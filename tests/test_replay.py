import json

import pytest

import config
from db.database import connect
from evaluation.replay import replay, validate_frozen_configuration, list_saved_runs, load_saved_run


def _events():
    return [{"attempt_id": f"fixed-{i}", "timestamp": f"2026-08-01T09:00:{i:02}",
             "user_id": f"user-{i}", "username": f"user-{i}",
             "ip_address": "203.0.113.7", "device_id": "stuffing-device",
             "login_success": False, "dob": "1992-01-15", "declared_age": 34,
             "issue_date": "2024-01-01", "expiry_date": "2030-01-01",
             "phone": f"MOCK-{i}", "liveness_state": "PASS",
             "attack_type": "stuffing", "attack_variant": "EASY"} for i in range(12)]


def test_replay_twice_preserves_rows_and_isolates_history(tmp_path):
    conn = connect(":memory:")
    first = replay(conn, events=_events(), output_dir=tmp_path, face_required=False)
    second = replay(conn, events=_events(), output_dir=tmp_path, face_required=False)
    assert not first["errors"] and not second["errors"]
    assert len(first["rows"]) == len(second["rows"]) == 12
    assert first["run_id"] != second["run_id"]
    assert first["metadata"]["input_sha256"] == second["metadata"]["input_sha256"]
    assert first["metadata"]["traffic_mode"] == "custom-events"
    assert first["metadata"]["seed"] is None
    assert conn.execute("SELECT count(*) FROM attempts").fetchone()[0] == 24
    assert [r["credential_score"] for r in first["rows"]] == [r["credential_score"] for r in second["rows"]]
    assert first["rows"][-1]["credential_score"] >= 90
    assert first["rows"][0]["credential_score"] == 0
    assert conn.execute("SELECT count(*) FROM evaluation_runs").fetchone()[0] == 2
    assert json.loads(open(first["artifacts"]["manifest_json"], encoding="utf-8").read())["input_count"] == 12
    conn.close()


def test_final_test_requires_frozen_validation_and_rejects_changes(tmp_path, monkeypatch):
    conn = connect(":memory:")
    with pytest.raises(ValueError, match="frozen validation"):
        replay(conn, "final-test", events=_events(), output_dir=tmp_path)
    validation = replay(conn, events=_events(), output_dir=tmp_path, freeze=True)
    assert not validation["errors"]
    result = replay(conn, "final-test", events=_events(), output_dir=tmp_path)
    assert not result["errors"]
    assert result["metadata"]["frozen_validation_run"] == validation["run_id"]
    monkeypatch.setattr(config, "ALLOW_MAX", config.ALLOW_MAX + 1)
    with pytest.raises(ValueError, match="changed"):
        validate_frozen_configuration(tmp_path)
    conn.close()


def test_malformed_replay_event_does_not_stop_next_event(tmp_path):
    conn = connect(":memory:")
    result = replay(conn, events=[None, _events()[0]], output_dir=tmp_path)
    assert len(result["errors"]) == 1
    assert result["errors"][0]["index"] == 0
    assert len(result["rows"]) == 1
    assert result["metrics"]["counts"]["submitted"] == 2
    assert result["metrics"]["counts"]["errors"] == 1
    assert result["rows"][0]["decision"] == "STEP-UP"
    assert result["rows"][0]["total_risk"] < config.ALLOW_MAX
    conn.close()


def test_saved_results_survive_reconnect_and_reject_path_traversal(tmp_path):
    database = tmp_path / "audit.db"
    conn = connect(database)
    original = replay(conn, events=_events(), output_dir=tmp_path)
    conn.close()
    conn = connect(database)
    manifests = list_saved_runs(conn)
    assert len(manifests) == 1
    assert manifests[0]["run_id"] == original["run_id"]
    loaded = load_saved_run(conn, original["run_id"], tmp_path)
    assert loaded["metrics"] == original["metrics"]
    assert len(loaded["rows"]) == 12
    assert loaded["rows"][-1]["total_risk"] == original["rows"][-1]["total_risk"]
    with pytest.raises(ValueError, match="Invalid saved run ID"):
        load_saved_run(conn, "../../config.py", tmp_path)
    conn.execute("DELETE FROM attempts WHERE run_id=?", (original["run_id"],))
    conn.commit()
    with pytest.raises(ValueError, match="missing or were cleared"):
        load_saved_run(conn, original["run_id"], tmp_path)
    conn.close()
