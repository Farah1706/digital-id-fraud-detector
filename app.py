"""Local digital identity fraud analyst console. Run with Streamlit."""
from __future__ import annotations

from datetime import date, datetime, timezone
from html import escape
import importlib
import json
import sqlite3
import sys
import uuid

import pandas as pd
import streamlit as st

import config
from db.database import connect, list_attempts, get_attempt, evidence_timeline
from detectors.document_fraud import model_status
from pipeline import process_attempt
import ui
import active_liveness
from demo_profiles import DEFAULT_PROFILE, DEMO_SCENARIOS, DEMO_SCENARIO_LABELS, form_values

# Every presentation helper this script calls. The names are checked before use
# so a mismatch is reported plainly instead of failing mid-render.
UI_CONTRACT = (
    "styles", "brandmark", "rail_label", "rail_health", "rail_footer", "header",
    "pill", "state_kind", "capability_label", "panel_head", "section_rule", "stat_row", "stepper",
    "verdict_banner", "signal_bars", "findings", "key_values", "notes",
    "panel_footer", "service_grid", "policy_bands", "safe_text", "hero", "timeline",
    "top_reason", "concise_reason", "liveness_label",
    "decision_chart", "risk_chart", "confusion_chart", "attack_chart",
    "COLORS", "TINTS", "ATTACK_LABELS", "RESPONSE",
)
# Same contract idea for the camera engine, so a server started before a
# liveness edit reloads it instead of failing mid-render.
LIVENESS_CONTRACT = (
    "ActiveLivenessSession", "TERMINAL_STATES", "active_liveness_component",
    "camera_error_message", "component_event_kind", "decode_component_frame",
    "is_new_component_event", "issue_attestation", "observe_frame", "warm_face_detector",
)


def _fresh(module, contract):
    """Return a local module that matches this script, reloading a stale one.

    A Streamlit server keeps imported modules in ``sys.modules`` for its whole
    life, and this project sets ``fileWatcherType = "none"`` because the source
    watcher destabilises torch. Streamlit still recompiles the main script on
    every rerun, so editing a helper module under a running server leaves the
    new app.py calling into the module that was imported at startup. Reload it
    here rather than letting that drift surface as an AttributeError.
    """
    if all(hasattr(module, name) for name in contract):
        return module
    name = module.__name__
    try:
        module = importlib.reload(module)
    except Exception:
        sys.modules.pop(name, None)
        module = importlib.import_module(name)
    missing = [item for item in contract if not hasattr(module, item)]
    if missing:
        st.error(f"The {name} module does not match this application build. "
                 f"Missing: {', '.join(missing)}. Restart the app to reload it.")
        st.stop()
    return module


ui = _fresh(ui, UI_CONTRACT)
active_liveness = _fresh(active_liveness, LIVENESS_CONTRACT)
st.set_page_config(page_title="Identity Assurance | Fraud Intelligence", layout="wide",
                   initial_sidebar_state="expanded")
ui.styles()

PAGES = ["Verification", "Analyst", "Replay & Evaluation", "System Status"]


def doc_status():
    try:
        return model_status()
    except Exception as exc:
        return {"status": "Degraded", "ready": False,
                "reason": f"Document model unavailable ({type(exc).__name__})"}


def face_status():
    try:
        from detectors.face_verification import model_status as face_model_status
        return face_model_status()
    except (ImportError, AttributeError):
        return {"status": "Unavailable", "ready": False, "reason": "FaceNet weights are not bundled."}


def _new_scenario_scope():
    """Start a clean manual scenario namespace without deleting audit history."""
    st.session_state["scenario_scope"] = f"scenario-{uuid.uuid4().hex[:8]}"


def _load_demo_scenario():
    """Load a purpose-labelled scenario into a fresh, private history scope."""
    label = st.session_state.get("demo_scenario", DEMO_SCENARIO_LABELS[0])
    scenario = DEMO_SCENARIOS[label]
    profile = scenario["profile"]
    values = form_values(profile, today=datetime.now(timezone.utc).date())
    if "age_delta" in scenario:
        values["declared_age"] += int(scenario["age_delta"])
    for field in ("issue_date", "expiry_date"):
        if field in scenario:
            values[field] = scenario[field]
    values.update(scenario.get("overrides", {}))
    for field, value in values.items():
        if field in {"dob", "issue_date", "expiry_date"}:
            value = date.fromisoformat(value)
        st.session_state[f"identity_{field}"] = value
    st.session_state["identity_login_result"] = "Success" if values.get("login_success", True) else "Failure"
    st.session_state["demo_scenario_loaded"] = label
    st.session_state["demo_liveness"] = "PASS"
    # Uploaded files belong to the previous manual case. Clearing them here
    # keeps a scenario switch from silently mixing evidence across cases.
    for key in ("document_upload", "selfie_upload", "active_liveness_result",
                "active_component_event_id", "active_liveness_session"):
        st.session_state.pop(key, None)
    st.session_state.pop("last_attempt_id", None)
    _new_scenario_scope()


def evaluation_scale() -> int:
    return 255 if config.REPLAY_RESEARCH_DOCUMENTS else config.REPLAY_EVENT_COUNT


SOURCE_LABELS = {
    "interactive": "LIVE",
    "demo": "DEMO · SCENARIO",
    "replay": "REPLAY",
}


def _source_label(row: dict) -> str:
    """Human-readable traffic origin; private scopes and IDs stay internal."""
    return SOURCE_LABELS.get(row.get("source"), "UNKNOWN")


def _scenario_label(row: dict) -> str:
    evidence = row.get("evidence_json") or row.get("evidence") or {}
    if isinstance(evidence, dict):
        value = evidence.get("scenario_label")
        if value:
            return str(value)
    return "Demo scenario"


def _pretty_time(value) -> str:
    """Format a stored UTC timestamp with an explicit date and time."""
    if not value:
        return "—"
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.strftime("%d %b %Y · %H:%M:%S UTC")
    except (TypeError, ValueError, OverflowError):
        return str(value).replace("T", " ") + " UTC"


def _time_context(row: dict) -> list[tuple[str, str]]:
    """Return source-specific time labels instead of an ambiguous Time field."""
    if row.get("source") == "replay":
        return [("Source", "REPLAY"), ("Event time", _pretty_time(row.get("timestamp"))),
                ("Processed", _pretty_time(row.get("processed_at")))]
    if row.get("source") == "demo":
        return [("Source", "DEMO · SCENARIO"),
                ("Scenario", _scenario_label(row)),
                ("Attempt time", _pretty_time(row.get("timestamp")))]
    return [("Source", "LIVE"), ("Attempt time", _pretty_time(row.get("timestamp")))]


def _run_rows(conn):
    """Return replay runs ordered by processing time, with event time separate."""
    try:
        return [dict(row) for row in conn.execute(
            "SELECT attempts.run_id, COUNT(*) AS event_count, "
            "MAX(attempts.timestamp) AS event_ended_at, "
            "evaluation_runs.created_utc AS processed_at, evaluation_runs.split "
            "FROM attempts LEFT JOIN evaluation_runs "
            "ON evaluation_runs.run_id = attempts.run_id "
            "WHERE attempts.run_id IS NOT NULL "
            "GROUP BY attempts.run_id, evaluation_runs.created_utc, evaluation_runs.split "
            "ORDER BY COALESCE(evaluation_runs.created_utc, MAX(attempts.rowid)) DESC"
        )]
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):
            raise
        return [dict(row) for row in conn.execute(
            "SELECT run_id, COUNT(*) AS event_count, MAX(timestamp) AS event_ended_at, "
            "NULL AS processed_at, NULL AS split FROM attempts WHERE run_id IS NOT NULL "
            "GROUP BY run_id ORDER BY MAX(rowid) DESC"
        )]


# ---------------------------------------------------------------- case detail

def case_detail(conn, row, *, compact=False):
    """Verdict, module signals, findings and linked activity for one attempt."""
    ui.verdict_banner(row, config.ALLOW_MAX, config.STEP_UP_MAX)
    st.write("")
    ui.key_values(_time_context(row))
    st.write("")
    ui.signal_bars(row, config.MODULE_SUSPICIOUS_THRESHOLD)
    evidence = row.get("evidence_json") or {}
    raw_reasons = list(dict.fromkeys((row.get("policy_reasons") or []) + (row.get("reasons") or [])))
    seen, shown = set(), []
    for reason in raw_reasons:
        text = ui.concise_reason(reason)
        if text not in seen:
            seen.add(text)
            shown.append((reason, text))
    st.write("")
    left, right = st.columns([1, 1], gap="small")
    with left:
        with st.container(border=True, key=f"panel_findings_{'a' if compact else 'v'}"):
            ui.panel_head("Decision evidence", ui.RESPONSE.get(row.get("decision"), ui.RESPONSE["STEP-UP"]))
            ui.findings(shown[:5], row.get("policy_reasons") or [])
            credential = evidence.get("credential", {})
            biometric = evidence.get("biometric", {})
            similarity = row.get("face_similarity")
            ui.section_rule("Measurements")
            ui.key_values([
                ("Face similarity", "Not available" if similarity is None else f"{similarity:.3f}"),
                ("Face verdict", row.get("face_verdict", "UNAVAILABLE")),
                ("Liveness", ui.liveness_label(row)),
                ("Biometric score", f"{float(biometric.get('face_risk') or 0):.0f} face / "
                                    f"{float(biometric.get('liveness_risk') or 0):.0f} liveness"),
                ("Credential activity", f"{credential.get('ip_attempts', 0)} IP attempts · "
                                        f"{credential.get('ip_failures', 0)} failures · "
                                        f"{credential.get('device_distinct_usernames', 0)} device accounts"),
                ("Processing time", f"{float(row.get('processing_ms') or 0):.0f} ms"),
            ])
    with right:
        with st.container(border=True, key=f"panel_timeline_{'a' if compact else 'v'}"):
            ui.panel_head("Linked activity", f"IP {config.IP_WINDOW_SECONDS}s · device "
                                             f"{config.DEVICE_WINDOW_SECONDS // 60}min")
            ui.timeline(evidence_timeline(conn, row, limit=config.TIMELINE_LIMIT))
    with st.expander("Full evidence record"):
        st.caption("Audit record · decisions are simulated and carry no external enforcement.")
        st.caption("Recorded reasons")
        for reason in raw_reasons:
            st.text(ui.safe_text(reason))
        st.caption("Structured evidence")
        st.json(evidence)


# ---------------------------------------------------------------- verification

def verification(conn):
    document_ready, face_ready = doc_status(), face_status()
    document_state = document_ready.get("status", "Degraded")
    face_state = face_ready.get("status", "Unavailable")
    ui.header("Verification", "Identity verification",
              "Review identity evidence and receive an explainable allow, step-up or block decision.",
              ui.pill(f"Document analysis {ui.capability_label(document_state)}",
                      ui.state_kind(ui.capability_label(document_state))) + " "
              + ui.pill(f"Face verification {ui.capability_label(face_state)}",
                        ui.state_kind(ui.capability_label(face_state))))

    has_document = st.session_state.get("document_upload") is not None
    has_selfie = (st.session_state.get("selfie_upload") is not None or
                  st.session_state.get("active_liveness_result", {}).get("state") == "VERIFIED")
    decided = bool(st.session_state.get("last_attempt_id"))
    ui.stepper([
        ("Identity and login", "done"),
        ("Document", "done" if has_document else "active"),
        ("Biometrics", "done" if has_selfie else ("active" if has_document else "idle")),
        ("Decision", "done" if decided else ("active" if has_document or has_selfie else "idle")),
    ])

    demo, liveness = False, "PASS"
    demo = st.toggle("Demo mode", value=False, key="demo_mode",
                     help="Loads a repeatable walkthrough scenario with isolated history.")
    if demo:
        selected_scenario = st.selectbox("Demo scenario", DEMO_SCENARIO_LABELS, key="demo_scenario")
        st.button("Load scenario", key="load_demo_scenario", on_click=_load_demo_scenario,
                  type="primary", use_container_width=True)
        if "scenario_scope" not in st.session_state:
            _new_scenario_scope()
        loaded = st.session_state.get("demo_scenario_loaded")
        if loaded == selected_scenario:
            st.caption(f"Loaded: {loaded}")
        elif loaded:
            st.caption("Press Load scenario to apply the selected case.")
        with st.expander("Advanced demo controls"):
            liveness = st.selectbox("Liveness outcome", ["PASS", "UNCERTAIN", "FAIL"],
                                     key="demo_liveness")

    defaults = form_values(today=datetime.now(timezone.utc).date())
    st.session_state.setdefault("identity_login_result", "Success")
    for field, value in defaults.items():
        if field in {"dob", "issue_date", "expiry_date"}:
            value = date.fromisoformat(value)
        st.session_state.setdefault(f"identity_{field}", value)

    with st.container(border=True, key="panel_identity"):
        # One card, three labelled groups: who is claimed, the login attempt
        # itself, and where it came from. One four-track grid is reused by every
        # group, so a field in the second row sits directly under the field
        # above it. Unused tracks stay empty rather than stretching two fields
        # across the full width.
        ui.panel_head("Claimed identity and login event", "Fictional values only")
        today = datetime.now(timezone.utc).date()
        ui.section_rule("Claimed subject")
        a, b, c, d = st.columns(4)
        user_id = a.text_input("User ID", key="identity_user_id", max_chars=100)
        dob = b.date_input("Date of birth", key="identity_dob",
                           min_value=date(1900, 1, 1), max_value=date(2035, 1, 1))
        age = c.number_input("Declared age", min_value=0, max_value=config.MAX_DECLARED_AGE,
                             key="identity_declared_age", step=1)
        # The account name and the outcome of the sign-in belong to the login
        # event, not to the claimed subject: they are what the credential layer
        # scores.
        ui.section_rule("Login event")
        a, b, c, d = st.columns(4)
        username = a.text_input("Username", key="identity_username", max_chars=100,
                                help="The account name used to sign in. No password is collected.")
        login = b.selectbox("Login result", ["Success", "Failure"], key="identity_login_result")
        phone = c.text_input("Phone token", key="identity_phone", max_chars=100)
        ui.section_rule("Device and network")
        a, b, c, d = st.columns(4)
        ip = a.text_input("IP address", key="identity_ip_address", max_chars=45)
        device = b.text_input("Device ID", key="identity_device_id", max_chars=100)

    left, right = st.columns(2, gap="medium")
    document = selfie = None
    biometric_mode = "Upload / demo"
    active_event = None
    active_view = st.session_state.get("active_liveness_result") or {"state": "WAITING_FOR_FACE", "progress": 0.0}
    with left:
        with st.container(border=True, key="panel_document"):
            ui.panel_head("Identity document")
            document = st.file_uploader("Upload document image", key="document_upload",
                                        type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"])
            a, b = st.columns(2)
            issue = a.date_input("Issue date", key="identity_issue_date",
                                 min_value=date(1900, 1, 1), max_value=date(2040, 1, 1))
            expiry = b.date_input("Expiry date", key="identity_expiry_date",
                                  min_value=date(1900, 1, 1), max_value=date(2050, 1, 1))
            if not document_ready.get("ready"):
                st.caption("Visual forgery model unavailable. Metadata forensics remain active.")
            # The camera card beside this one is intrinsically tall. Close this
            # card on what the upload is actually checked against.
            ui.panel_footer("Checks performed", [
                "Visual forgery model",
                "Metadata forensics",
                "Exact-content reuse",
            ])
    with right:
        with st.container(border=True, key="panel_biometrics"):
            # The liveness mode an attempt will record is stated up front, so an
            # uploaded still is never mistaken for a live challenge result.
            selected_mode = "Upload / demo" if demo else st.session_state.get(
                "biometric_mode", "Live verification")
            if demo:
                badge = ui.pill("Simulated scenario", "off")
            elif selected_mode == "Live verification":
                badge = ui.pill("Active challenge", "info")
            else:
                badge = ui.pill("Simulated upload", "off")
            ui.panel_head("Biometrics", "", badge)
            biometric_mode = st.radio("Biometric path", ["Live verification", "Upload / demo"],
                                      horizontal=True, key="biometric_mode",
                                      disabled=demo)
            if demo:
                biometric_mode = "Upload / demo"
            if biometric_mode == "Live verification":
                st.caption("Start the camera, then follow each instruction.")
                # Load MTCNN before the timed challenge. Paying the lazy-load
                # cost on the first captured frame used to burn the session
                # budget and end the attempt before a face could be presented.
                if not st.session_state.get("face_detector_warm"):
                    with st.spinner("Preparing the local face detector…"):
                        st.session_state["face_detector_warm"] = active_liveness.warm_face_detector()
                if not st.session_state.get("face_detector_warm"):
                    st.caption("The local face detector is unavailable, so live verification cannot run. "
                               "Use Upload / demo for this attempt.")
                # Only the step being measured right now is handed to the browser.
                component_state = {
                    "state": active_view.get("state", "WAITING_FOR_FACE"),
                    "challenge": active_view.get("challenge"),
                    "reason": active_view.get("reason"),
                    "progress": active_view.get("progress", 0.0),
                    "stage_label": active_view.get("stage_label", ""),
                }
                active_event = active_liveness.active_liveness_component(component_state, key="active_liveness_camera")
                # A Streamlit rerun replays the component's last value, so act
                # on a payload exactly once.
                if active_liveness.is_new_component_event(
                        active_event, st.session_state.get("active_component_event_id")):
                    st.session_state["active_component_event_id"] = active_event.get("event_id")
                    # The browser may report what happened to the camera and hand
                    # over frames. Anything else in the payload, including any
                    # claim that a step or the session passed, is ignored.
                    kind = active_liveness.component_event_kind(active_event)
                    if kind == "camera_started":
                        # Timings a person can actually meet on camera. Detection
                        # thresholds, required consecutive frames and movement
                        # logic are untouched defaults.
                        session = active_liveness.ActiveLivenessSession(
                            no_face_grace_seconds=12.0)
                        st.session_state["active_liveness_session"] = session
                        st.session_state["active_liveness_result"] = session.start()
                    elif kind == "reset":
                        st.session_state.pop("active_liveness_session", None)
                        st.session_state.pop("active_liveness_result", None)
                    elif kind == "camera_denied":
                        # The component reports why: denied, missing, busy or a
                        # live-but-blank feed. Recording all of them as a denial
                        # would misdescribe the evidence.
                        st.session_state.pop("active_liveness_session", None)
                        st.session_state["active_liveness_result"] = {
                            "state": "UNAVAILABLE", "progress": 0.0,
                            "reason": active_liveness.camera_error_message(active_event.get("reason"))}
                    elif kind == "frame":
                        session = st.session_state.get("active_liveness_session")
                        frame_bytes = active_liveness.decode_component_frame(active_event.get("frame_b64"))
                        if session is not None and frame_bytes:
                            view = active_liveness.observe_frame(frame_bytes, session)
                            st.session_state["active_liveness_result"] = view
                            if view.get("state") in active_liveness.TERMINAL_STATES:
                                try:
                                    token = active_liveness.issue_attestation(session)
                                    event = dict(user_id=user_id, username=username, phone=phone,
                                      ip_address=ip, device_id=device, login_success=login == "Success",
                                      dob=dob.isoformat(), declared_age=int(age), issue_date=issue.isoformat(),
                                      expiry_date=expiry.isoformat(), source="interactive", face_required=True,
                                      liveness_attestation=token, liveness_mode="active_challenge",
                                      timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"))
                                    with st.spinner("Completing local face match and writing the audit record…"):
                                        row = process_attempt(event, conn,
                                            document_bytes=document.getvalue() if document else None,
                                            document_name=document.name if document else None,
                                            selfie_bytes=frame_bytes)
                                    st.session_state["last_attempt_id"] = row["attempt_id"]
                                    st.session_state.pop("active_liveness_session", None)
                                    st.session_state["active_liveness_result"] = view
                                except (ValueError, RuntimeError, OSError) as exc:
                                    st.session_state["active_liveness_result"] = {**view, "state": "UNAVAILABLE",
                                        "reason": "The camera result could not be committed safely; use additional verification."}
                                    st.caption(ui.safe_text(exc))
            else:
                selfie = st.file_uploader("Upload selfie", key="selfie_upload",
                                          type=["png", "jpg", "jpeg", "webp"])
                st.caption("Compared with the portrait on the uploaded document. Without a usable pair the "
                           "check returns UNAVAILABLE, which adds no fraud risk but still requires "
                           "additional verification.")
                st.caption("An uploaded still records simulated liveness and does not prove a live person.")

    live_mode = biometric_mode == "Live verification"
    submitted = st.button("Run verification", type="primary", key="verify_submit",
                          disabled=live_mode)
    if live_mode:
        # The live path commits itself the moment the challenge reaches a
        # terminal state, so the manual control is disabled rather than absent.
        st.caption("Live verification submits automatically once the camera challenge finishes. "
                   "Switch to Upload / demo to submit manually.")
    if submitted:
        event = dict(user_id=user_id, username=username, phone=phone, ip_address=ip, device_id=device,
                     login_success=login == "Success", dob=dob.isoformat(), declared_age=int(age),
                     issue_date=issue.isoformat(), expiry_date=expiry.isoformat(),
                      source="demo" if demo else "interactive", face_required=True,
                       history_scope=st.session_state.get("scenario_scope") if demo else None,
                       scenario_label=st.session_state.get("demo_scenario") if demo else None,
                        liveness_state=liveness,
                       liveness_mode="simulated_demo" if demo else "simulated_upload",
                     timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"))
        with st.spinner("Scoring credential, identity, document and biometric evidence…"):
            row = process_attempt(event, conn,
                                  document_bytes=document.getvalue() if document else None,
                                  document_name=document.name if document else None,
                                  selfie_bytes=selfie.getvalue() if selfie else None)
        st.session_state["last_attempt_id"] = row["attempt_id"]

    if st.session_state.get("last_attempt_id"):
        row = get_attempt(conn, st.session_state["last_attempt_id"])
        if row:
            st.write("")
            ui.section_rule("Decision")
            case_detail(conn, row)


# ---------------------------------------------------------------- analyst

def dashboard(conn):
    runs = _run_rows(conn)
    stored = conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
    ui.header("Analyst", "Case review",
              "Triage attempts by source, inspect the evidence behind a decision and follow linked activity.",
              ui.pill(f"{stored:,} stored attempts", "info"))

    # Source is the first decision a reviewer makes.  Live/manual is first so
    # a just-submitted verification is immediately discoverable; replay remains
    # available as an explicit historical scope.  A replay-only legacy database
    # keeps its former default until the first live attempt exists.
    has_interactive = conn.execute("SELECT 1 FROM attempts WHERE source='interactive' LIMIT 1").fetchone()
    legacy_scope_mode = bool(runs and not has_interactive)
    scope_options = (["Latest evaluation run"] if legacy_scope_mode else []) + [
        "Live / manual", "Demo scenarios", "Replay / validation", "All attempts"]
    if legacy_scope_mode:
        scope_options.append("All stored traffic")
    legacy_scope = {"Interactive verification": "Live / manual",
                    "Scenario verification": "Demo scenarios",
                    "All stored traffic": "All stored traffic"}
    def _scope_format(value):
        return {"Interactive verification": "Live / manual",
                "Scenario verification": "Demo scenarios",
                "All stored traffic": "All stored traffic"}.get(value, value)
    a, b, c = st.columns([1.5, 1, 1])
    scope = a.selectbox("Source", scope_options, format_func=_scope_format, key="traffic_scope")
    scope = legacy_scope.get(scope, scope)
    decision = b.selectbox("Decision", ["All decisions", "BLOCK", "STEP-UP", "ALLOW"])
    run_id, history_scope, source, where, params = None, None, None, "", []
    if scope == "Latest evaluation run":
        run_id = runs[0]["run_id"]
        where, params = " WHERE run_id = ?", [run_id]
        scope_note = f"Latest replay run · {_pretty_time(runs[0].get('processed_at'))}"
    elif scope in {"Live / manual", "Demo scenarios", "Replay / validation"}:
        source = {"Live / manual": "interactive", "Demo scenarios": "demo",
                  "Replay / validation": "replay"}[scope]
        where, params = " WHERE source = ?", [source]
        scope_note = {"interactive": "Current interactive attempts", "demo": "Loaded demo scenarios",
                      "replay": "Historical validation traffic"}[source]
        if source == "replay" and runs:
            run_labels = {r["run_id"]: (
                f"{('Validation' if r.get('split') == 'validation' else 'Final' if r.get('split') == 'final-test' else 'Replay')} run · "
                f"{_pretty_time(r.get('processed_at')) if r.get('processed_at') else 'processing time unavailable'} · "
                f"{r['event_count']:,} events") for r in runs}
            chosen = c.selectbox("Replay run", ["All replay runs"] + list(run_labels),
                                 format_func=lambda value: run_labels.get(value, value),
                                 key="historical_run")
            if chosen != "All replay runs":
                run_id = chosen
                where += " AND run_id = ?"
                params.append(run_id)
                scope_note = run_labels[chosen]
    elif scope in {"All attempts", "All stored traffic"}:
        # On the combined view, an optional replay-run selector keeps the
        # historical subset auditable without exposing internal run IDs.
        if runs:
            if scope == "All stored traffic":
                # Compatibility for old replay-only sessions and test
                # databases. The normal release path uses the source-labelled
                # selector below and never exposes the run ID.
                legacy_labels = {f"{str(r.get('event_ended_at') or '').replace('T', ' ')} UTC · "
                                f"{r['event_count']:,} events · {r['run_id']}": r["run_id"] for r in runs}
                chosen = c.selectbox("Run", ["Everything"] + list(legacy_labels), key="historical_run")
                if chosen != "Everything":
                    run_id = legacy_labels[chosen]
                    where, params = " WHERE run_id = ?", [run_id]
                    scope_note = chosen
                else:
                    scope_note = "All stored attempts"
            else:
                run_labels = {r["run_id"]: (
                    f"{('Validation' if r.get('split') == 'validation' else 'Final' if r.get('split') == 'final-test' else 'Replay')} run · "
                    f"{_pretty_time(r.get('processed_at')) if r.get('processed_at') else 'processing time unavailable'} · "
                    f"{r['event_count']:,} events") for r in runs}
                chosen = c.selectbox("Replay run (optional)", ["All replay runs"] + list(run_labels),
                                     format_func=lambda value: run_labels.get(value, value),
                                     key="historical_run")
                if chosen != "All replay runs":
                    run_id = chosen
                    where, params = " WHERE run_id = ?", [run_id]
                    scope_note = run_labels[chosen]
                else:
                    scope_note = "Live, demo and replay attempts"
        else:
            scope_note = "Live, demo and replay attempts"

    summary = dict(conn.execute(
        "SELECT COUNT(*) total, SUM(decision='ALLOW') allowed, SUM(decision='STEP-UP') stepup, "
        "SUM(decision='BLOCK') blocked, AVG(processing_ms) latency FROM attempts" + where, params).fetchone())
    total = summary["total"] or 0
    share = lambda value: f"{(value or 0) / total:.0%} of scope" if total else "—"
    ui.stat_row([
        ("Attempts", f"{total:,}", scope_note[:42], "accent"),
        ("Allowed", f"{summary['allowed'] or 0:,}", share(summary["allowed"]), "allow"),
        ("Step-up", f"{summary['stepup'] or 0:,}", share(summary["stepup"]), "stepup"),
        ("Blocked", f"{summary['blocked'] or 0:,}", share(summary["blocked"]), "block"),
        ("Mean latency", f"{summary['latency'] or 0:.0f} ms", "Scoring and durable write", "neutral"),
    ])
    if not total:
        st.write("")
        st.info("No attempts in this scope yet.")
        st.button("Open the evaluation workspace", type="primary",
                  on_click=lambda: st.session_state.__setitem__("nav", "Replay & Evaluation"))
        return

    rows = list_attempts(conn, limit=500, decision=None if decision == "All decisions" else decision,
                         run_id=run_id, history_scope=history_scope, source=source)
    st.write("")
    if not rows:
        st.info("No attempts match these filters.")
        return

    with st.container(border=True, key="panel_queue"):
        ui.panel_head("Attempt queue", f"{len(rows):,} most recent matching events")
        records = [{"Source": _source_label(r),
                    "Scenario": _scenario_label(r) if r.get("source") == "demo" else "—",
                    "Attempt time": _pretty_time(r.get("timestamp")) if r.get("source") != "replay" else "—",
                    "Event time": _pretty_time(r.get("timestamp")) if r.get("source") == "replay" else "—",
                    "Processed": _pretty_time(r.get("processed_at")) if r.get("source") == "replay" else "—",
                    "Username": r.get("username"),
                    "IP address": r.get("ip_address"), "Device": r.get("device_id"),
                    "Risk": r.get("total_risk"), "Decision": r.get("decision"),
                    "Leading evidence": ui.top_reason(r)} for r in rows]
        styled = pd.DataFrame(records).style.map(
            lambda value: f"color:{ui.COLORS.get(value, '#344955')};"
                          f"background-color:{ui.TINTS.get(value, '#FFFFFF')};font-weight:650",
            subset=["Decision"])
        st.dataframe(styled, hide_index=True, use_container_width=True, height=286,
                     column_config={
                         "Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%.0f"),
                         "Leading evidence": st.column_config.TextColumn("Leading evidence", width="large")})

    st.write("")
    labels = {r["attempt_id"]: f"{_source_label(r)} · "
              f"{_pretty_time(r.get('timestamp'))} · {r.get('decision')}"
              for r in rows}
    ui.section_rule("Case detail")
    selected = st.selectbox("Attempt", list(labels), format_func=lambda x: labels[x],
                            label_visibility="collapsed")
    case_detail(conn, get_attempt(conn, selected), compact=True)

    st.write("")
    with st.container(border=True, key="panel_trends"):
        ui.panel_head("Activity in this scope", "Decision mix and risk distribution over time")
        a, b = st.columns([1, 1.7], gap="large")
        with a:
            st.plotly_chart(ui.decision_chart(rows), use_container_width=True,
                            config={"displayModeBar": False})
        with b:
            st.plotly_chart(ui.risk_chart(rows), use_container_width=True,
                            config={"displayModeBar": False})


# ---------------------------------------------------------------- evaluation

def _headline(metrics):
    view = metrics.get("intervention", {})
    counts = metrics.get("counts", {})
    decisions = counts.get("decisions", {})
    return view, counts, decisions


def replay_page(conn):
    from evaluation.replay import replay, list_saved_runs, load_saved_run

    saved = list_saved_runs(conn)
    frozen_final = next((item for item in saved if item.get("split") == "final-test"), None)
    ui.header("Evaluation", "Replay and evaluation",
              "Detection performance measured on the shipped fixture cohort, with a frozen final result retained as auditable evidence.",
              ui.pill(f"{evaluation_scale()} events per cohort", "info"))

    final_details = None
    # The retained result carries four figures with their denominators, so it
    # gets the wider track of the pair.
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        if frozen_final:
            try:
                final_result = load_saved_run(conn, frozen_final["run_id"])
                view, counts, decisions = _headline(final_result["metrics"])
                # Denominators travel with the headline figures. A precision of
                # 100% read on its own is easily mistaken for total accuracy.
                true_positives = int(view.get("tp", 0) or 0)
                false_positives = int(view.get("fp", 0) or 0)
                missed = int(view.get("fn", 0) or 0)
                clean = int(view.get("tn", 0) or 0)
                interventions = true_positives + false_positives
                attacks = true_positives + missed
                legitimate = false_positives + clean
                ui.hero("Frozen final evaluation", "",
                        [("Precision", f"{view.get('precision', 0):.0%}",
                          f"{true_positives} / {interventions} interventions"),
                         ("Recall", f"{view.get('recall', 0):.1%}",
                          f"{true_positives} / {attacks} attacks"),
                         ("Legitimate FPR", f"{view.get('false_positive_rate', 0):.1%}",
                          f"{false_positives} / {legitimate} legitimate"),
                         ("Attempts", f"{counts.get('total', 0):,}",
                          f"{counts.get('fraud', 0)} attacks · {counts.get('legitimate', 0)} legitimate")],
                        f"{counts.get('errors', 0)} processing errors",
                        "Locked")
                final_details = (frozen_final, final_result.get("metadata") or {}, view, counts)
            except (ValueError, OSError):
                # The seed is spent even if the scored rows are no longer loadable,
                # so the run control stays closed and the exported metrics stand.
                ui.hero("Frozen final evaluation", "Consumed; scored records unavailable",
                        [("Status", "Consumed", "The reserved seed has been used"),
                         ("Reruns", "Not permitted", "Exported metrics remain the evidence")],
                        "", "Locked")
                final_details = (frozen_final, {}, {}, {})
        else:
            ui.hero("Final evaluation", "Not yet frozen",
                    [("Status", "Pending", "Freeze a clean validation configuration first"),
                     ("Runs allowed", "1", "The cohort becomes read-only after one run")])
    with right:
        with st.container(border=True, key="panel_run"):
            ui.panel_head("Validation replay", "Safe to repeat")
            required = st.radio("Face verification policy", ["Required", "Rules-only baseline"],
                                horizontal=True) == "Required"
            freeze = st.checkbox("Freeze this configuration after a clean run", value=True)
            start_validation = st.button("Run validation replay", type="primary", use_container_width=True)
            st.caption("Repeatable research traffic is written to Analyst for review.")

    if final_details:
        record, final_metadata, final_view, final_counts = final_details
        with st.expander("Evaluation details"):
            snapshot = final_metadata.get("snapshot", {}) if isinstance(final_metadata, dict) else {}
            if final_view:
                # Wilson bounds, computed from the stored counts. Every headline
                # figure here sits on a boundary, where a normal approximation
                # would report a zero-width interval and imply false certainty.
                ui.section_rule("95% confidence intervals")
                ui.key_values(confidence_rows(final_view))
                st.caption("Wilson score intervals on the stored counts. They describe this cohort of "
                           f"{final_counts.get('total', 0)} attempts, not production accuracy.")
            ui.section_rule("Provenance")
            ui.key_values([
                ("Run", record.get("run_id", "—")),
                ("Traffic seed", record.get("seed", "—")),
                ("Replay run", _pretty_time(record.get("created_utc"))),
                ("Runs permitted", "1, already consumed"),
                ("Frozen from", final_metadata.get("frozen_validation_run") or "—"),
                ("Configuration digest", str(snapshot.get("sha256", ""))[:16] or "—"),
            ])
            st.caption("Retained from the snapshot frozen at the time of the run. It is never rerun. The "
                       "cohort is source-disjoint from validation but overlaps a superseded historical "
                       "final, so no never-scored claim is made.")

    run_split = "validation" if start_validation else None
    if run_split is None and not frozen_final:
        with st.expander("Final test controls"):
            st.caption("Reserved for the single final assessment. Requires a matching frozen validation "
                       "configuration and consumes a new seed.")
            if st.button("Run the final test once", use_container_width=True):
                run_split = "final-test"

    if run_split:
        progress = st.progress(0.0, text=f"Starting {run_split} replay…")

        def advance(done, total):
            progress.progress(min(1.0, done / max(total, 1)),
                              text=f"Scored {done} of {total} attempts")

        try:
            result = replay(conn, split=run_split, face_required=required,
                            freeze=freeze if run_split == "validation" else False,
                            progress_callback=advance)
            progress.empty()
            st.session_state["last_replay"] = result
            st.session_state["saved_evaluation"] = "Current session"
            st.success(f"{len(result['rows'])} attempts evaluated with "
                       f"{len(result['errors'])} processing errors. Records are available in Analyst.")
        except (ValueError, RuntimeError, OSError) as exc:
            progress.empty()
            st.error("The replay could not complete. Review the details before trying again.")
            with st.expander("Details"):
                st.caption(ui.safe_text(exc, "No further detail is available."))

    saved = list_saved_runs(conn)
    result = st.session_state.get("last_replay")
    st.write("")
    if saved:
        labels = {item["run_id"]:
                  f"{'Final test' if item['split'] == 'final-test' else 'Validation'} run · "
                  f"processed {_pretty_time(item.get('created_utc'))} · "
                  f"{'face required' if item.get('face_required', True) else 'rules-only'}"
                  for item in saved}
        options = (["Current session"] if result else []) + list(labels)
        if st.session_state.get("saved_evaluation") not in options:
            st.session_state["saved_evaluation"] = options[0]
        ui.section_rule("Results")
        chosen = st.selectbox("Evaluation result", options,
                              format_func=lambda value: labels.get(value, "Latest session result"),
                              key="saved_evaluation", label_visibility="collapsed")
        if chosen != "Current session":
            try:
                result = load_saved_run(conn, chosen)
            except (ValueError, OSError) as exc:
                result = None
                st.warning("That saved evaluation is unavailable. Choose another result.")
                with st.expander("Details"):
                    st.caption(ui.safe_text(exc, "No further detail is available."))
    if result:
        render_metrics(result)
    else:
        st.info("Run a validation replay to measure detection performance.")


def confidence_rows(view):
    """95% Wilson intervals for the three headline rates, from stored counts."""
    from evaluation.metrics import wilson_interval

    true_positives = int(view.get("tp", 0) or 0)
    false_positives = int(view.get("fp", 0) or 0)
    missed = int(view.get("fn", 0) or 0)
    clean = int(view.get("tn", 0) or 0)
    rows = []
    for label, successes, total in (
            ("Precision", true_positives, true_positives + false_positives),
            ("Recall", true_positives, true_positives + missed),
            ("Legitimate false-positive rate", false_positives, false_positives + clean)):
        share = successes / total if total else 0.0
        low, high = wilson_interval(successes, total)
        rows.append((f"{label} · {successes} / {total}",
                     f"{share:.1%}   95% CI {low:.1%} to {high:.1%}"))
    return rows


def operating_point(view):
    """Four figures, each shown with the denominator it was computed from."""
    true_positives = int(view.get("tp", 0) or 0)
    false_positives = int(view.get("fp", 0) or 0)
    missed = int(view.get("fn", 0) or 0)
    clean = int(view.get("tn", 0) or 0)
    ui.stat_row([
        ("Precision", f"{float(view.get('precision', 0) or 0):.1%}",
         f"{true_positives} of {true_positives + false_positives} interventions were attacks", "accent"),
        ("Recall", f"{float(view.get('recall', 0) or 0):.1%}",
         f"{true_positives} of {true_positives + missed} attacks intervened", "accent"),
        ("F1", f"{float(view.get('f1', 0) or 0):.1%}", "Balance of precision and recall", "neutral"),
        ("Legitimate FPR", f"{float(view.get('false_positive_rate', 0) or 0):.1%}",
         f"{false_positives} of {false_positives + clean} legitimate attempts intervened", "stepup"),
    ])


def _event_window(rows) -> str:
    stamps = [str(row.get("timestamp")) for row in rows if row.get("timestamp")]
    if not stamps:
        return "—"
    ordered = sorted(stamps)
    return f"{_pretty_time(ordered[0])} — {_pretty_time(ordered[-1])}"


def render_metrics(result):
    metrics, rows = result["metrics"], result["rows"]
    metadata = result.get("metadata") or result.get("manifest") or {}
    split = metadata.get("split") or result["run_id"].rsplit("-", 1)[0]
    counts = metrics.get("counts", {})
    decisions = counts.get("decisions", {})
    policy = "Face required" if metadata.get("face_required", True) else "Rules-only baseline"
    stamp = str(metadata.get("created_utc", "")).replace("T", " ")

    st.write("")
    if stamp:
        st.caption(f"{'Final' if split == 'final-test' else 'Validation'} run: {_pretty_time(stamp)} · "
                   f"Dataset event window: {_event_window(rows)}")
    ui.stat_row([
        ("Cohort", "Frozen final" if split == "final-test" else "Validation",
         f"{policy} · {stamp} UTC" if stamp else policy, "accent"),
        ("Evaluated", f"{len(rows):,}", f"{counts.get('fraud', 0)} labelled attacks", "neutral"),
        ("Allowed", f"{decisions.get('ALLOW', 0):,}", "No intervention", "allow"),
        ("Step-up", f"{decisions.get('STEP-UP', 0):,}", "Additional verification", "stepup"),
        ("Blocked", f"{decisions.get('BLOCK', 0):,}", "Denied", "block"),
        ("Errors", f"{len(result.get('errors', [])):,}", "Processing failures", "neutral"),
    ])

    st.write("")
    operational, strict, risk_only = st.tabs(
        ["Operational · step-up or block", "Strict · block only", "Fraud risk only"])
    with operational:
        st.caption("STEP-UP and BLOCK both count as intervention.")
        operating_point(metrics.get("intervention", {}))
    with strict:
        st.caption("Only BLOCK counts as intervention.")
        operating_point(metrics.get("strict_block", {}))
    with risk_only:
        st.caption("Excludes STEP-UP decisions caused only by incomplete required verification.")
        operating_point(metrics.get("risk_only_intervention", {}))

    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        with st.container(border=True, key="panel_confusion"):
            ui.panel_head("Confusion matrix", "Operational view")
            st.plotly_chart(ui.confusion_chart(metrics.get("intervention", {})),
                            use_container_width=True, config={"displayModeBar": False})
    with b:
        with st.container(border=True, key="panel_recall"):
            ui.panel_head("Detection by attack class",
                          f"Module score ≥ {config.MODULE_SUSPICIOUS_THRESHOLD}")
            st.plotly_chart(ui.attack_chart(metrics.get("per_attack", [])),
                            use_container_width=True, config={"displayModeBar": False})

    st.write("")
    with st.container(border=True, key="panel_breakdown"):
        ui.panel_head("Attack coverage", "Each class is scored by its own detector module")
        attack_rows = []
        for row in metrics.get("per_attack", []):
            variants = {r.get("attack_variant"): r for r in metrics.get("per_variant", [])
                        if r.get("attack_type") == row.get("attack_type")}
            attack_rows.append({
                "Attack class": ui.ATTACK_LABELS.get(row["attack_type"], row["attack_type"]),
                "Detected": f"{row.get('detected', 0)} / {row.get('support', 0)}",
                "Recall": row.get("recall", 0),
                "Easy": variants.get("EASY", {}).get("recall", 0),
                "Hard": variants.get("HARD", {}).get("recall", 0)})
        st.dataframe(pd.DataFrame(attack_rows), hide_index=True, use_container_width=True,
                     column_config={key: st.column_config.ProgressColumn(key, min_value=0, max_value=1,
                                                                         format="percent")
                                    for key in ["Recall", "Easy", "Hard"]})
        latency = metrics.get("latency", {})
        sanity = metrics.get("biometric_synthetic_sanity", {})
        complete = metrics.get("legitimate_complete_verification", {}) or {}
        ui.section_rule("Run characteristics")
        ui.key_values([
            ("Same-identity face pairs correct",
             f"{sanity.get('same_identity', {}).get('correct', 0)} of "
             f"{sanity.get('same_identity', {}).get('support', 0)}"),
            ("Different-identity pairs correct",
             f"{sanity.get('different_identity', {}).get('correct', 0)} of "
             f"{sanity.get('different_identity', {}).get('support', 0)}"),
            ("Legitimate attempts with complete verification",
             f"{complete.get('support', 0)}, of which {complete.get('false_positives', 0)} intervened"),
            ("Documents scored by the classifier", f"{metrics.get('document_cnn_inferences', 0)}"),
            ("Latency mean / median / p95",
             f"{latency.get('mean_ms', 0):.0f} / {latency.get('median_ms', 0):.0f} / "
             f"{latency.get('p95_ms', 0):.0f} ms"),
        ])

    st.write("")
    with st.expander("Run provenance"):
        # A curated summary rather than the raw manifest: the stored manifest
        # fingerprints source files by absolute path, which is host detail.
        snapshot = metadata.get("snapshot", {})
        interval_view = metrics.get("intervention", {})
        if interval_view:
            ui.section_rule("95% confidence intervals")
            ui.key_values(confidence_rows(interval_view))
            ui.section_rule("Run")
        ui.key_values([
            ("Run", metadata.get("run_id", result["run_id"])),
            ("Cohort", "Frozen final" if split == "final-test" else "Validation"),
            ("Traffic seed", metadata.get("seed", "—")),
            ("Replay run", _pretty_time(stamp) if stamp else "—"),
            ("Dataset event window", _event_window(rows)),
            ("Face policy", policy),
            ("Document cohort", metadata.get("document_source", "—")),
            ("Events submitted / scored",
             f"{metadata.get('input_count', 0)} / {metadata.get('processed_count', 0)}"),
            ("Processing errors", metadata.get("error_count", 0)),
            ("Configuration digest", str(snapshot.get("sha256", ""))[:16] or "—"),
            ("Frozen from", metadata.get("frozen_validation_run") or "—"),
            ("Configuration stable during run",
             "Yes" if metadata.get("snapshot_stable_during_run") else "No"),
        ])
        st.caption("The complete manifest, including source and model fingerprints, is written beside the "
                   "run's exported metrics for audit.")
        if result.get("errors"):
            st.caption(f"{len(result['errors'])} events failed to process.")
    with st.expander("Per-attempt results and export"):
        st.dataframe(pd.DataFrame([{k: r.get(k) for k in
                                    ["attempt_id", "attack_type", "attack_variant", "total_risk",
                                     "risk_decision", "decision"]} for r in rows]),
                     hide_index=True, use_container_width=True)
        a, b = st.columns(2)
        a.download_button("Metrics JSON", json.dumps(metrics, indent=2, default=str),
                          file_name=f"{result['run_id']}_metrics.json", mime="application/json")
        # Internal fixture locations are dropped from the download; the run's own
        # attempts.csv beside the metrics keeps the full audit columns.
        export = pd.DataFrame(rows).drop(columns=["document_path"], errors="ignore")
        b.download_button("Attempts CSV", export.to_csv(index=False),
                          file_name=f"{result['run_id']}_attempts.csv", mime="text/csv")


# ---------------------------------------------------------------- system

def liveness_state(face):
    """Interactive component state: Active only while a challenge is running."""
    session = st.session_state.get("active_liveness_session")
    if session is not None and getattr(session, "state", "") not in active_liveness.TERMINAL_STATES:
        return "Active"
    return "Standby" if face.get("status") in {"Ready", "Standby"} else "Unavailable"


def system_page(conn):
    document, face = doc_status(), face_status()
    # These are capability states, not verdicts. Available means the service can
    # run; Standby means an interactive component is idle.
    components = [
        ("Evidence store", "Ready", "Audit records and linked activity"),
        ("Credential detector", "Ready", "Login velocity, failure streaks and account fan-out"),
        ("Identity detector", "Ready", "Attribute consistency and cross-record reuse"),
        ("Document analysis", document.get("status", "Degraded"),
         "Document image and metadata checks"),
        ("Face verification", face.get("status", "Unavailable"),
         "Document-to-selfie comparison"),
        ("Active liveness", liveness_state(face),
         "Randomized camera challenge"),
    ]
    words = [ui.capability_label(state) for _, state, _ in components]
    impaired = [name for (name, _, _), word in zip(components, words)
                if word in {"Degraded", "Unavailable"}]
    status_parts = []
    for word in ("Available", "Active", "Standby", "Simulated"):
        count = words.count(word)
        if count:
            status_parts.append(f"{count} {word.lower()}")
    if impaired:
        status_parts.append(f"{len(impaired)} impaired")
    ui.header("System", "Service status",
              "Current service availability and decision policy.",
              ui.pill(" · ".join(status_parts), "ok" if not impaired else "warn"))
    ui.service_grid(components)

    # Historical evaluation metadata is deliberately separated from the live
    # capability grid above.  A replay's event window can be old by design;
    # this card states when the run was actually processed.
    try:
        latest = conn.execute(
            "SELECT run_id, split, created_utc, metadata_json FROM evaluation_runs "
            "ORDER BY created_utc DESC, rowid DESC LIMIT 1"
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            latest = None
        else:
            raise
    if latest:
        try:
            metadata = json.loads(latest["metadata_json"])
        except (TypeError, ValueError):
            metadata = {}
        label = "Latest validation run" if latest["split"] == "validation" else "Latest evaluation run"
        with st.container(border=True, key="panel_evaluation_state"):
            ui.panel_head("Evaluation evidence", "Historical run metadata")
            ui.key_values([
                (label, _pretty_time(latest["created_utc"])),
                ("Frozen final", "Locked · 255 attempts" if any(
                    item.get("split") == "final-test" for item in _run_rows(conn)
                ) else "Not yet frozen"),
                ("Validation events", f"{metadata.get('input_count', 0):,} generated events"),
            ])

    st.write("")
    # Decision policy stands on its own now, so it takes the full width instead
    # of a half column left over from a card that no longer exists.
    with st.container(border=True, key="panel_policy"):
        ui.panel_head("Decision policy", "Applied after fraud scoring")
        ui.policy_bands(
            [("Allow", f"0 – {config.ALLOW_MAX}", "Continue verification", "allow"),
             ("Step-up", f"{config.ALLOW_MAX + 1} – {config.STEP_UP_MAX}", "Additional checks", "stepup"),
             ("Block", f"{config.STEP_UP_MAX + 1} – 100", "Deny and review", "block")],
            [("Module suspicion", f"score ≥ {config.MODULE_SUSPICIOUS_THRESHOLD}"),
             ("Correlation bonus", f"+{config.TWO_MODULE_BONUS} two · +{config.THREE_PLUS_MODULE_BONUS} three"),
             ("Uncorroborated CNN",
              f"advisory, capped at {min(config.DOCUMENT_CNN_STANDALONE_CAP, config.STEP_UP_MAX):.0f} / 100"),
             ("Face match", f"cosine ≥ {config.FACE_MATCH_THRESHOLD:.2f}"),
             ("Face review", f"cosine ≥ {config.FACE_REVIEW_THRESHOLD:.2f}"),
             ("Missing verification", "step-up, adds no fraud risk")])
        st.caption("Biometric score is the larger of face and liveness risk. An unavailable face check "
                   "adds no fraud risk yet still raises the decision to at least step-up.")

    st.write("")
    with st.expander("Technical details"):
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown('<div class="panel-head"><span class="title">Document model</span></div>',
                        unsafe_allow_html=True)
            ui.key_values([
                ("Model", "ResNet-18 classifier"),
                ("Input", "Native-resolution patches, encoding-stress agreement"),
                ("Availability", ui.capability_label(document.get("status", "Degraded"))),
                ("Standalone cap", f"{min(config.DOCUMENT_CNN_STANDALONE_CAP, config.STEP_UP_MAX):.0f} / 100"),
                ("Corroboration needed", "Yes, before a denial"),
            ])
        with b:
            st.markdown('<div class="panel-head"><span class="title">Face verification</span></div>',
                        unsafe_allow_html=True)
            ui.key_values([
                ("Detector", "MTCNN"),
                ("Matcher", "FaceNet cosine similarity"),
                ("Availability", ui.capability_label(face.get("status", "Unavailable"))),
                ("Match threshold", f"≥ {config.FACE_MATCH_THRESHOLD:.2f} (provisional)"),
                ("Review threshold", f"≥ {config.FACE_REVIEW_THRESHOLD:.2f} (provisional)"),
            ])
            st.caption("Uploaded images, face crops and embeddings stay in memory. The audit record keeps "
                       "the similarity, the verdict and non-biometric explanation evidence only.")
    with st.expander("Evidence maintenance"):
        st.caption("Removes generated replay and scenario records. Interactive verification records are kept.")
        confirmed = st.checkbox("Confirm removal of generated records")
        if st.button("Clear generated records", disabled=not confirmed):
            from db.database import clear_generated_data
            count = clear_generated_data(conn, confirmed=True)
            st.session_state.pop("last_replay", None)
            st.success(f"Cleared {count} generated records.")


# ---------------------------------------------------------------- shell

with st.sidebar:
    ui.brandmark()
    ui.rail_label("Workspace")
    page = st.radio("Workspace", PAGES, key="nav", label_visibility="collapsed")
    st.divider()
    ui.rail_label("System health")
    _document, _face = doc_status(), face_status()
    # Named capability states, not just colours. Standby says the weights are
    # present and the network loads on first use, which is not the same as
    # loaded, and neither is a statement about any person being verified.
    ui.rail_health("Document analysis", _document.get("status", "Degraded"))
    ui.rail_health("Face verification", _face.get("status", "Unavailable"))
    ui.rail_health("Evidence store", "Ready")
    ui.rail_health("Active liveness", liveness_state(_face))

conn = connect()
try:
    {"Verification": verification, "Analyst": dashboard,
     "Replay & Evaluation": replay_page, "System Status": system_page}[page](conn)
finally:
    conn.close()
st.markdown('<div class="footer">Synthetic fixtures and fictional identities only.</div>',
            unsafe_allow_html=True)
