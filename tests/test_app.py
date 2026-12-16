"""Exercise actual Streamlit widgets/reruns, not just imported UI functions."""
import re
import sys
import types

import pytest
from streamlit.testing.v1 import AppTest

import config

STAT = re.compile(r'<span class="k">([^<]+)</span><span class="v">([^<]*)</span>')
SIGNAL = re.compile(r'<b>([^<]+)</b>\s*<em>([^<]*)</em>')


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ui.db")
    monkeypatch.setattr(config, 'REPLAY_RESEARCH_DOCUMENTS', False)
    monkeypatch.setattr(config, 'DOCUMENT_MODEL_PATH', tmp_path / 'ui_metadata_baseline.pt')
    return AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=45).run()


def assert_clean(app):
    assert not app.exception, [e.message for e in app.exception]


def markup(app):
    return " ".join(x.value for x in app.markdown)


def stats(app):
    """Headline stat cards, keyed by their label."""
    return dict(STAT.findall(markup(app)))


def signals(app):
    """Per-module risk scores rendered by the signal bars."""
    return dict(SIGNAL.findall(markup(app)))


def test_app_starts_against_a_stale_active_liveness_module(tmp_path, monkeypatch):
    """The camera engine gets the same staleness recovery as the ui module.

    A server started before ``warm_face_detector`` was added crashed the whole
    Verification page with an AttributeError. Recovery must not be limited to
    the presentation module.
    """
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "stale_live.db")
    monkeypatch.setattr(config, "REPLAY_RESEARCH_DOCUMENTS", False)
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "absent.pt")
    import active_liveness as current

    stale = types.ModuleType("active_liveness")
    stale.__file__ = current.__file__
    stale.__spec__ = current.__spec__
    # An older revision: the session class existed, the warm-up helper did not.
    stale.ActiveLivenessSession = current.ActiveLivenessSession
    stale.TERMINAL_STATES = set(current.TERMINAL_STATES)
    assert not hasattr(stale, "warm_face_detector")
    monkeypatch.setitem(sys.modules, "active_liveness", stale)

    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert hasattr(sys.modules["active_liveness"], "warm_face_detector")


def test_app_starts_against_a_stale_ui_module_left_in_sys_modules(tmp_path, monkeypatch):
    """A long-lived Streamlit server must not render against an outdated ui module.

    Streamlit recompiles the main script on every rerun but keeps imported
    modules in ``sys.modules`` for the life of the process, and this project
    disables the source watcher because it destabilises torch. Editing ui.py
    under a running server therefore leaves the new app.py calling helpers the
    in-memory module never had, which is how ``module 'ui' has no attribute
    'brandmark'`` reached a running demo.
    """
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "stale.db")
    monkeypatch.setattr(config, "REPLAY_RESEARCH_DOCUMENTS", False)
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "absent.pt")
    import ui as current

    stale = types.ModuleType("ui")
    stale.__file__ = current.__file__
    stale.__spec__ = current.__spec__
    # An older revision of the presentation module: styling only, none of the
    # rail, stat, verdict or signal helpers the current script calls.
    stale.styles = lambda: None
    stale.COLORS = dict(current.COLORS)
    assert not hasattr(stale, "brandmark")
    monkeypatch.setitem(sys.modules, "ui", stale)

    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    # The sidebar brandmark is the element that failed; it must be present again.
    assert 'class="brandmark"' in " ".join(x.value for x in app.markdown)
    # Reloading repopulates the module in place, so the healed module is what
    # the rest of the script went on to call.
    assert hasattr(sys.modules["ui"], "brandmark")


def test_app_reports_a_genuinely_incompatible_ui_module_without_a_traceback(tmp_path, monkeypatch):
    """If reloading cannot satisfy the contract, fail with a readable message."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "broken.db")
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "absent.pt")
    empty = types.ModuleType("ui")
    empty.__file__ = str(tmp_path / "ui.py")
    (tmp_path / "ui.py").write_text("styles = lambda: None\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "ui", empty)
    monkeypatch.syspath_prepend(str(tmp_path))

    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception, [e.message for e in app.exception]
    assert app.error, "an incompatible interface module must surface an explicit error"
    assert "does not match this application build" in app.error[0].value


@pytest.mark.parametrize("module_name, contract_name", [
    ("ui", "UI_CONTRACT"), ("active_liveness", "LIVENESS_CONTRACT")])
def test_local_module_contracts_cover_every_attribute_the_app_calls(module_name, contract_name):
    """Every local module app.py reaches into must be declared and complete.

    A long-lived Streamlit server keeps modules in sys.modules and this project
    disables the source watcher, so an attribute added after startup is only
    recovered if the module is listed in a contract the script checks.
    """
    import ast
    import importlib as _importlib

    module = _importlib.import_module(module_name)
    source = (config.PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called = {node.attr for node in ast.walk(tree)
              if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
              and node.value.id == module_name}
    assert called, f"expected app.py to call into {module_name}"
    missing = sorted(name for name in called if not hasattr(module, name))
    assert not missing, f"app.py calls {module_name} attributes that do not exist: {missing}"

    declared = next(
        {element.value for element in node.value.elts}
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == contract_name)
    assert called <= declared, f"{contract_name} omits: {sorted(called - declared)}"


def test_ui_module_provides_every_helper_the_app_calls():
    """Guard the contract itself, so a renamed helper fails here rather than live.

    Read from source instead of importing app.py, which would execute the whole
    script outside a Streamlit run.
    """
    import ast

    import ui

    source = (config.PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    # Real attribute access only, so prose mentioning ui.py cannot register.
    called = {node.attr for node in ast.walk(tree)
              if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
              and node.value.id == "ui"}
    assert called, "expected app.py to call presentation helpers"
    missing = sorted(name for name in called if not hasattr(ui, name))
    assert not missing, f"app.py calls ui helpers that ui.py does not define: {missing}"

    declared = next(
        {element.value for element in node.value.elts}
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "UI_CONTRACT")
    assert called <= declared, f"UI_CONTRACT omits helpers app.py calls: {sorted(called - declared)}"


HOST_DETAIL = re.compile(
    r"""(?xi)
    [A-Za-z]:[\\/]{1,2}Users            # a developer machine path
  | \bpython(?:3(?:\.\d+)?)?\s+-m\s     # a CLI invocation
  | \bSQLite\s+\d+\.\d+                 # engine version
  | \bPython\s+3\.\d+\.\d+              # interpreter version
    """)


def rendered_text(app):
    """Everything a person can read on the page, disclosures included."""
    parts = []
    for group in (app.markdown, app.caption, app.text, app.code, app.error,
                  app.warning, app.info, app.success):
        parts.extend(str(element.value) for element in group)
    return " ".join(parts)


@pytest.mark.parametrize("page", ["Verification", "Analyst", "Replay & Evaluation", "System Status"])
def test_pages_never_expose_host_paths_versions_or_commands(app, page):
    """The interface is for analysts and judges, not for the build machine.

    Model and status information must be communicated without filesystem
    layout, interpreter versions or developer commands, including inside any
    Technical details disclosure.
    """
    app.radio(key="nav").set_value(page).run()
    assert_clean(app)
    for expander in app.expander:
        assert not HOST_DETAIL.search(str(expander.label)), expander.label
    leaked = HOST_DETAIL.findall(rendered_text(app))
    assert not leaked, f"{page} exposes host detail: {leaked[:5]}"


def test_safe_text_redacts_host_detail_but_keeps_product_language():
    import ui

    assert "C:" not in ui.safe_text(r"load failed (C:\Users\dev\project\model\resnet18.pt)")
    assert "…" in ui.safe_text(r"Evidence store: C:\Users\dev\fraud.db")
    assert "python -m" not in ui.safe_text("run python -m model.precache_facenet while online")
    assert "…" in ui.safe_text("could not open release_fixtures/documents/est_id_23.jpg")
    unchanged = "Face cosine similarity 0.981: MATCH; provisional match threshold 0.65"
    assert ui.safe_text(unchanged) == unchanged
    assert ui.safe_text("") == "Details withheld"


def test_all_pages_start_and_second_launch_preserves_data(app):
    assert_clean(app)
    app.button(key="verify_submit").click().run()
    assert_clean(app)
    assert "STEP-UP" in markup(app)
    for page in ["Analyst", "Replay & Evaluation", "System Status", "Verification"]:
        app.radio(key="nav").set_value(page).run()
        assert_clean(app)
    again = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=45).run()
    again.radio(key="nav").set_value("Analyst").run()
    assert_clean(again)
    assert stats(again)["Attempts"] == "1"


def test_empty_dashboard_navigation(app):
    app.radio(key="nav").set_value("Analyst").run()
    assert_clean(app)
    next(b for b in app.button if b.label == "Open the evaluation workspace").click().run()
    assert_clean(app)
    assert app.radio(key="nav").value == "Replay & Evaluation"


def test_block_headline_is_fraud_evidence_not_unavailable_face():
    from ui import top_reason
    row = dict(decision="BLOCK", risk_decision="BLOCK",
               reasons=["Exact document SHA-256 reused by 1 other user ID"],
               policy_reasons=["Face verification unavailable — manual or additional verification required"])
    assert top_reason(row).startswith("Exact document")
    row.update(decision="STEP-UP", risk_decision="ALLOW")
    assert top_reason(row).startswith("Face verification unavailable")


def test_replay_renders_measured_results(app, tmp_path, monkeypatch):
    from evaluation.replay import replay as actual_replay
    import evaluation.replay as replay_module

    def isolated_replay(conn, **kwargs):
        return actual_replay(conn, output_dir=tmp_path / "results", **kwargs)

    monkeypatch.setattr(replay_module, "replay", isolated_replay)
    app.radio(key="nav").set_value("Replay & Evaluation").run()
    next(b for b in app.button if b.label == "Run validation replay").click().run(timeout=90)
    assert_clean(app)
    assert stats(app)["Evaluated"] == "235"
    app.radio(key="nav").set_value("Analyst").run()
    assert_clean(app)
    assert stats(app)["Attempts"] == "235"


def test_verification_reruns_do_not_submit_and_scores_render(app):
    app.text_input[0].set_value("DEMO-UI-EDIT").run()
    assert_clean(app)
    from db.database import connect
    conn = connect()
    assert conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 0
    conn.close()
    app.button(key="verify_submit").click().run()
    assert_clean(app)
    scored = signals(app)
    assert all(label in scored for label in ["Credential", "Identity", "Document", "Biometric"])
    assert scored["Biometric"] == "0"
    assert "Current attempt" in markup(app)
    assert "STEP-UP" in markup(app)
    assert any("Fraud risk is unchanged" in c.value for c in app.caption)
    assert not app.get("form")


def test_analyst_headline_order_and_evidence_available(app):
    app.button(key="verify_submit").click().run()
    app.radio(key="nav").set_value("Analyst").run()
    assert_clean(app)
    assert list(stats(app))[:5] == ["Attempts", "Allowed", "Step-up", "Blocked", "Mean latency"]
    # Full evidence stays reachable; the redesign only moves it behind a disclosure.
    assert any(e.label == "Full evidence record" for e in app.expander)
    assert "Current attempt" in markup(app)


def test_timeline_escapes_event_text_and_bounds_history(monkeypatch):
    import ui
    rendered = []
    monkeypatch.setattr(ui.st, "markdown", lambda text, **kwargs: rendered.append(text))
    rows = [dict(timestamp=f"2026-01-01T14:02:{i:02d}", username="<script>alert(1)</script>",
                 login_success=False, relationship="current attempt" if i == 11 else "same device")
            for i in range(12)]
    ui.timeline(rows)
    assert rendered[0].count('<div class="event ') == 10
    assert "<script>" not in rendered[0]
    assert "Current attempt" in rendered[0]
    assert "14:02:11" in rendered[0]


def test_stat_and_signal_markup_escapes_untrusted_values(monkeypatch):
    import ui
    rendered = []
    monkeypatch.setattr(ui.st, "markdown", lambda text, **kwargs: rendered.append(text))
    ui.stat_row([("<b>label</b>", "<i>1</i>", "<u>hint</u>", "accent")])
    ui.signal_bars({"credential_score": 90, "synthetic_score": 0,
                    "document_score": 0, "biometric_score": 0})
    joined = " ".join(rendered)
    assert "<b>label</b>" not in joined and "&lt;b&gt;label&lt;/b&gt;" in joined
    assert 'class="signal hot"' in joined


# ------------------------------------------------------------ product chrome
def test_streamlit_developer_chrome_is_disabled_by_configuration():
    """The jury must see the product, not Deploy, Rerun, Settings or Clear cache.

    This is pinned to the supported client configuration rather than to CSS,
    because a CSS rule keyed on Streamlit's own markup silently stops working
    when that markup changes.
    """
    import tomllib

    settings = tomllib.loads((config.PROJECT_ROOT / ".streamlit" / "config.toml")
                             .read_text(encoding="utf-8"))
    assert settings["client"]["toolbarMode"] == "minimal"
    # An uncaught error must not paint this machine's paths onto the screen.
    assert settings["client"]["showErrorDetails"] in {"type", "none"}


def test_biometric_panel_states_which_liveness_mode_will_be_recorded(app):
    """An uploaded still must never be presented as a live challenge result."""
    markup_text = markup(app)
    assert "Active challenge" in markup_text
    app.radio(key="biometric_mode").set_value("Upload / demo").run()
    assert_clean(app)
    switched = markup(app)
    assert "Simulated upload" in switched
    assert "Active challenge" not in switched


def test_panel_footer_escapes_untrusted_values():
    import ui as ui_module
    rendered = []
    original = ui_module.st.markdown
    ui_module.st.markdown = lambda body, **kwargs: rendered.append(body)
    try:
        ui_module.panel_footer("<b>cap</b>", ["<script>alert(1)</script>"])
    finally:
        ui_module.st.markdown = original
    assert "<script>" not in rendered[0]
    assert "&lt;script&gt;" in rendered[0]
    assert "&lt;b&gt;cap&lt;/b&gt;" in rendered[0]


# --------------------------------------------------- jury-build stability
def test_streamlit_is_pinned_to_the_version_the_layout_was_verified_against():
    """The UI leans on Streamlit's own markup, so the version cannot float.

    A minor upgrade moves test ids and emotion class ordering, which silently
    degrades the form styling and can bring the developer toolbar back.
    """
    import streamlit

    pinned = [line.strip() for line in
              (config.PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
              if line.strip().lower().startswith("streamlit")]
    assert pinned == [f"streamlit=={streamlit.__version__}"], pinned
    locked = (config.PROJECT_ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
    assert f"streamlit=={streamlit.__version__}" in locked


def test_component_status_reads_as_capability_not_as_a_verdict():
    """"Face verification: Ready" reads as "this face has been verified"."""
    import ui as ui_module

    assert ui_module.capability_label("Ready") == "Available"
    assert ui_module.capability_label("Standby") == "Standby"
    for source in ("Degraded", "Unavailable", "Simulated", "Active"):
        assert ui_module.capability_label(source) == source
    # Available and Standby are both healthy; only real faults read as warnings.
    assert ui_module.state_kind("Available") == "ok"
    assert ui_module.state_kind("Standby") == "info"
    assert ui_module.state_kind("Degraded") == "warn"
    assert ui_module.state_kind("Unavailable") == "off"


def test_system_status_never_labels_a_component_ready(app):
    app.radio(key="nav").set_value("System Status").run()
    assert_clean(app)
    rendered = markup(app)
    assert "Available" in rendered
    assert ">Ready<" not in rendered, "capability status must not read as a verdict"


def test_product_ui_carries_no_methodology_or_limitation_sections(app):
    """Those belong in the documentation, not permanently in the product."""
    banned = ("How to read these results", "Full methodology notes", "Known limits",
              "Technical limitations", "Read before interpreting results")
    for page in ("Verification", "Analyst", "Replay & Evaluation", "System Status"):
        app.radio(key="nav").set_value(page).run()
        assert_clean(app)
        text = markup(app) + " ".join(str(item.value) for item in app.caption)
        for phrase in banned:
            assert phrase not in text, (page, phrase)


def test_verification_presents_the_login_event_as_part_of_the_flow(app):
    """The brief grades a mock flow containing document, liveness and login."""
    rendered = markup(app)
    assert "Login event" in rendered
    assert "Claimed subject" in rendered
    assert "Identity and login" in rendered
    labels = [str(item.label) for item in app.selectbox] + [str(item.label) for item in app.text_input]
    assert "Login result" in labels and "Username" in labels
