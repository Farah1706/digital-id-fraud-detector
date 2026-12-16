import hashlib
import json
import shutil
from pathlib import Path

import pytest

import config
import pipeline
from db.database import connect
from evaluation.replay import replay
from simulator import research_evidence
from simulator.traffic_generator import generate_traffic


def _event(attempt_id="a", *, user_id="user-a", scope="scenario-a"):
    return {
        "attempt_id": attempt_id, "timestamp": "2026-09-08T12:00:00",
        "user_id": user_id, "username": user_id, "ip_address": "203.0.113.20",
        "device_id": f"device-{user_id}", "login_success": True,
        "dob": "1996-01-01", "declared_age": 30, "issue_date": "2021-01-01",
        "expiry_date": "2031-01-01", "phone": f"phone-{user_id}",
        "liveness_state": "PASS", "source": "demo", "history_scope": scope,
        "face_required": False,
    }


def test_new_manifests_and_snapshots_contain_portable_paths(tmp_path):
    conn = connect(":memory:")
    result = replay(conn, events=[_event()], output_dir=tmp_path, face_required=False)
    manifest = json.loads(Path(result["artifacts"]["manifest_json"]).read_text(encoding="utf-8"))
    assert manifest["snapshot"]["configuration"]["PROJECT_ROOT"] == "."
    assert all(not str(item["path"]).startswith(("C:/", "C:\\"))
               for item in manifest["snapshot"]["source_fingerprints"])
    stored = json.loads(conn.execute("SELECT artifacts_json FROM evaluation_runs").fetchone()[0])
    assert all(not Path(value).is_absolute() for value in stored.values())
    conn.close()


def test_final_test_is_single_use_for_one_frozen_snapshot(tmp_path):
    conn = connect(":memory:")
    events = [_event()]
    replay(conn, events=events, output_dir=tmp_path, face_required=False, freeze=True)
    replay(conn, "final-test", events=events, output_dir=tmp_path, face_required=False)
    with pytest.raises(ValueError, match="already consumed"):
        replay(conn, "final-test", events=events, output_dir=tmp_path, face_required=False)
    conn.close()


def test_same_second_timeline_and_demo_scopes_are_causal(monkeypatch):
    def inspect(raw, name):
        return {"score": 0, "sha256": hashlib.sha256(raw).hexdigest(), "phash": None,
                "evidence": {"metadata_score": 0, "available": True}, "reasons": [], "validation_errors": []}

    monkeypatch.setattr(pipeline.document_fraud, "inspect_document", inspect)
    monkeypatch.setattr(pipeline.face_verification, "verify", lambda *args: {
        "similarity": None, "verdict": "UNAVAILABLE", "risk": 0, "reasons": [], "evidence": {}
    })
    conn = connect(":memory:")
    raw = b"demo-document"
    first = pipeline.process_attempt(_event("first"), conn, raw, "demo.png")
    second = pipeline.process_attempt(_event("second", user_id="user-b", scope="scenario-a"), conn, raw, "demo.png")
    fresh = pipeline.process_attempt(_event("fresh", user_id="user-c", scope="scenario-b"), conn, raw, "demo.png")
    assert first["decision"] == "ALLOW"
    assert second["synthetic_score"] == 90 and second["decision"] == "BLOCK"
    assert fresh["synthetic_score"] == 0 and fresh["decision"] == "ALLOW"
    conn.close()


def test_research_fixture_sha_is_checked_fail_closed(tmp_path, monkeypatch):
    catalog = json.loads(Path(config.SIDTD_REPLAY_CATALOG).read_text(encoding="utf-8"))
    row = next(item for item in catalog if item["cohort"] == "validation")
    fixture_root = tmp_path / "fixtures"
    fixture_path = fixture_root / row["path"]
    fixture_path.parent.mkdir(parents=True)
    shutil.copy2(Path(config.SIDTD_REPLAY_CATALOG).parent / row["path"], fixture_path)
    (fixture_root / "catalog.json").write_text(json.dumps([row]), encoding="utf-8")
    monkeypatch.setattr(config, "SIDTD_REPLAY_CATALOG", fixture_root / "catalog.json")
    assert research_evidence.load_pools("validation", 1)
    fixture_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 integrity"):
        research_evidence.load_pools("validation", 1)


def test_research_portrait_transform_is_run_id_independent():
    first = generate_traffic("validation", "run-a", research_documents=True, seed=4242)
    second = generate_traffic("validation", "run-b", research_documents=True, seed=4242)
    assert len(first) == len(second) == 255
    assert [(row["document_path"], row["selfie_transform_seed"]) for row in first] == [
        (row["document_path"], row["selfie_transform_seed"]) for row in second
    ]


def test_lone_surrogates_are_rejected_before_database_binding():
    raw = _event()
    raw["username"] = chr(0xD800)
    normalized, errors = pipeline.normalize_event(raw)
    assert normalized["username"] is None
    assert any("invalid Unicode" in error for error in errors)
