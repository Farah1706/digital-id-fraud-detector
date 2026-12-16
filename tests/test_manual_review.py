"""Regressions for the final manual review: actual inputs, history and presentation."""
from datetime import date
import hashlib
import json

import pytest
from streamlit.testing.v1 import AppTest

import config
from db.database import connect, insert_attempt, list_attempts
from demo_profiles import (DEFAULT_PROFILE, DEMO_SCENARIO_LABELS, DEMO_SCENARIOS,
                           FORGED_PROFILE, EXPIRED_PROFILE, PROFILES, form_values)
from model.build_demo_assets import walkthrough
from ui import concise_reason, liveness_label


@pytest.fixture(scope="module")
def measured():
    return {r["scenario"]: r for r in walkthrough({"root": config.PROJECT_ROOT / "demo_assets"},
                                                today=date(2026, 9, 10))}


@pytest.mark.parametrize("scenario,decision,identity,credential,face", [
    ("legitimate_allow", "ALLOW", 0, 0, "MATCH"),
    ("missing_selfie", "STEP-UP", 0, 0, "UNAVAILABLE"),
    ("wrong_selfie", "BLOCK", 0, 0, "MISMATCH"),
    ("forged_document", "STEP-UP", 0, 0, "MATCH"),
    ("forged_document_and_wrong_face", "BLOCK", 0, 0, "MISMATCH"),
    ("age_mismatch", "STEP-UP", 35, 0, "MATCH"),
    ("impossible_dates", "STEP-UP", 40, 0, "MATCH"),
    ("expired_document", "STEP-UP", 40, 0, "MATCH"),
    ("exact_reuse_1", "ALLOW", 0, 0, "MATCH"),
    ("exact_reuse_2", "BLOCK", 90, 0, "MATCH"),
    ("credential_stuffing_3", "ALLOW", 0, 0, "MATCH"),
    ("credential_stuffing_4", "STEP-UP", 0, 55, "MATCH"),
    ("credential_stuffing_1", "ALLOW", 0, 0, "MATCH"),
    ("credential_stuffing_2", "ALLOW", 0, 0, "MATCH"),
    ("uncertain_liveness", "STEP-UP", 0, 0, "MATCH"),
    ("failed_liveness", "BLOCK", 0, 0, "MATCH"),
    ("invalid_document", "STEP-UP", 0, 0, "UNAVAILABLE"),
    ("shared_contact_1", "STEP-UP", 0, 0, "UNAVAILABLE"),
    ("shared_contact_2", "STEP-UP", 0, 0, "UNAVAILABLE"),
    ("shared_contact_3", "STEP-UP", 0, 0, "UNAVAILABLE"),
    ("shared_contact_4", "STEP-UP", 25, 0, "UNAVAILABLE"),
    ("shared_contact_5", "STEP-UP", 25, 0, "UNAVAILABLE"),
    ("shared_contact_6", "STEP-UP", 55, 45, "UNAVAILABLE"),
])
def test_coherent_manual_scenarios(measured, scenario, decision, identity, credential, face):
    row = measured[scenario]
    assert (row["decision"], row["identity"], row["credential"], row["face_verdict"]) == \
           (decision, identity, credential, face)


def test_clean_pair_is_existing_document_and_proxy_not_a_new_card(measured):
    root = config.PROJECT_ROOT
    raw = (root / "demo_assets" / PROFILES[DEFAULT_PROFILE]["document"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "8e49b14bfe30fd13459eb7bc6238ab9806cf8126bd237d4fcd8b407d5231ae65"
    assert raw == (root / "release_fixtures/documents/validation/bona_fide/svk_id_29.jpg").read_bytes()
    clean = measured["legitimate_allow"]
    assert clean["face_similarity"] > .95
    assert clean["total_risk"] < 5
    assert measured["missing_selfie"]["total_risk"] == clean["total_risk"]


def test_expiry_explanation_preserves_actual_condition(measured):
    reasons = [concise_reason(r) for r in measured["expired_document"]["reasons"]]
    assert any("expired on 2025-05-15" in r for r in reasons)
    assert not any("expiry precedes issue" in r for r in reasons)
    assert "precedes issue" in concise_reason("Document date inconsistency: expiry 2028-01-05 precedes issue 2029-01-05")
    assert "after attempt date" in concise_reason("Document date inconsistency: issue 2029-01-05 is after attempt date 2026-09-10")


@pytest.mark.parametrize("source,mode,expected", [
    ("replay", "simulated_upload", "simulated replay"),
    ("demo", "simulated_upload", "simulated demo"),
    ("interactive", "active", "active"),
    ("interactive", "simulated_upload", "simulated upload"),
])
def test_liveness_display_respects_origin_without_mutating_record(source, mode, expected):
    row = dict(source=source, liveness_state="PASS", liveness_mode=mode)
    before = dict(row)
    assert liveness_label(row) == f"PASS · {expected}"
    assert row == before


def test_scenario_filter_includes_independent_workspaces_without_mixing_history(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "scenario.db")
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "absent.pt")
    conn = connect()
    for name, scope, source in [("first", "scenario-a", "demo"), ("second", "scenario-b", "demo"),
                                ("legacy", "demo", "demo"), ("manual", "interactive", "interactive"),
                                ("frozen", "final-test-example", "replay")]:
        insert_attempt(conn, dict(attempt_id=name, timestamp="2026-09-10T12:00:00", username=name,
                                  history_scope=scope, source=source, decision="ALLOW", risk_decision="ALLOW",
                                  liveness_state="PASS", total_risk=0))
    assert len(list_attempts(conn, source="demo")) == 3
    assert len(list_attempts(conn, source="demo", history_scope="scenario-a")) == 1
    conn.close()
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=45).run()
    app.radio(key="nav").set_value("Analyst").run()
    app.selectbox(key="traffic_scope").set_value("Scenario verification").run()
    assert not app.exception
    assert set(app.dataframe[0].value["Username"]) == {"first", "second", "legacy"}
    for scope in ("Interactive verification", "Scenario verification"):
        app.selectbox(key="traffic_scope").set_value(scope).run()
    assert len(app.dataframe[0].value) == 3


def test_analyst_source_filter_uses_explicit_categories_and_finds_latest_manual(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "source-filter.db")
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "absent.pt")
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=45).run()
    app.button(key="verify_submit").click().run()
    app.radio(key="nav").set_value("Analyst").run()
    assert app.selectbox(key="traffic_scope").value == "Live / manual"
    assert set(app.selectbox(key="traffic_scope").options) == {
        "Live / manual", "Demo scenarios", "Replay / validation", "All attempts"
    }
    frame = app.dataframe[0].value
    assert frame.iloc[0]["Source"] == "LIVE"
    assert frame.iloc[0]["Attempt time"] != "—"
    assert frame.iloc[0]["Event time"] == "—"
    assert "Processed" in frame.columns


def test_replay_event_and_processing_times_are_separate_and_list_recency_is_processing_aware(tmp_path):
    conn = connect(tmp_path / "times.db")
    conn.execute("CREATE TABLE evaluation_runs (run_id TEXT PRIMARY KEY, split TEXT, created_utc TEXT, metadata_json TEXT, metrics_json TEXT, artifacts_json TEXT)")
    conn.execute("INSERT INTO evaluation_runs VALUES ('validation-time', 'validation', '2026-09-10T18:44:33', '{}', '{}', '{}')")
    insert_attempt(conn, dict(attempt_id="old-replay", timestamp="2026-08-01T09:00:00",
                              run_id="validation-time", history_scope="validation-time",
                              source="replay", username="replayed", decision="ALLOW"))
    insert_attempt(conn, dict(attempt_id="new-live", timestamp="2026-09-11T09:00:00",
                              history_scope="interactive", source="interactive",
                              username="manual", decision="ALLOW"))
    rows = list_attempts(conn)
    assert rows[0]["attempt_id"] == "new-live"
    replay = next(row for row in rows if row["attempt_id"] == "old-replay")
    assert replay["timestamp"] == "2026-08-01T09:00:00"
    assert replay["processed_at"] == "2026-09-10T18:44:33"
    conn.close()


def test_demo_scenario_load_updates_visible_values_without_exposing_identity_names(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "presets.db")
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "absent.pt")
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=45).run()
    assert app.date_input(key="identity_dob").value == date(1991, 9, 4)
    app.toggle(key="demo_mode").set_value(True).run()
    assert set(app.selectbox(key="demo_scenario").options) == set(DEMO_SCENARIO_LABELS)
    assert not any(name in DEMO_SCENARIO_LABELS for name in PROFILES)
    app.selectbox(key="demo_scenario").set_value("Expired document").run()
    app.button(key="load_demo_scenario").click().run()
    assert not app.exception
    for key in ("dob", "issue_date", "expiry_date"):
        assert app.date_input(key=f"identity_{key}").value.isoformat() == PROFILES[EXPIRED_PROFILE][key]
    assert app.number_input(key="identity_declared_age").value == form_values(EXPIRED_PROFILE)["declared_age"]
    assert app.text_input(key="identity_user_id").value == PROFILES[EXPIRED_PROFILE]["user_id"]
    app.selectbox(key="demo_scenario").set_value("Credential stuffing").run()
    app.button(key="load_demo_scenario").click().run()
    assert app.selectbox(key="identity_login_result").value == "Failure"
    assert app.text_input(key="identity_username").value == "acct_01"
    assert app.text_input(key="identity_device_id").value == "DEVICE-STUFF"
    assert "Rules-only baseline" not in " ".join(m.value for m in app.markdown)
    assert "Scenario workspace" not in " ".join(m.value for m in app.markdown)
    assert 'Synthetic fixtures and fictional identities only.' in ' '.join(m.value for m in app.markdown)
