"""Traffic presentation must not mix the current run with historical totals."""
import re

from streamlit.testing.v1 import AppTest

import config
from db.database import connect, insert_attempt

STAT = re.compile(r'<span class="k">([^<]+)</span><span class="v">([^<]*)</span>')


def stats(app):
    return dict(STAT.findall(" ".join(x.value for x in app.markdown)))


def test_analyst_defaults_to_latest_inserted_run_and_history_is_opt_in(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "scope.db")
    monkeypatch.setattr(config, "DOCUMENT_MODEL_PATH", tmp_path / "no-model.pt")
    conn = connect()
    for run, count, stamp, verdict, latency in [
        ("old", 2, "2026-09-01T12:00:00", "BLOCK", 100),
        ("latest", 3, "2026-08-01T12:00:00", "ALLOW", 10),
    ]:
        for index in range(count):
            insert_attempt(conn, dict(attempt_id=f"{run}-{index}", timestamp=stamp,
                                      username=f"{run}-{index}", run_id=run, history_scope=run,
                                      source="replay", decision=verdict, risk_decision=verdict,
                                      total_risk=80 if verdict == "BLOCK" else 0, processing_ms=latency))
    conn.close()
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=45).run()
    app.radio(key="nav").set_value("Analyst").run()
    assert not app.exception
    assert app.selectbox(key="traffic_scope").value == "Latest evaluation run"
    headline = stats(app)
    assert [headline[k] for k in ("Attempts", "Allowed", "Step-up", "Blocked", "Mean latency")] == \
        ["3", "3", "0", "0", "10 ms"]
    assert not any(s.label == "Run" for s in app.selectbox)
    assert set(app.dataframe[0].value["Username"]) == {"latest-0", "latest-1", "latest-2"}

    app.selectbox(key="traffic_scope").set_value("All stored traffic").run()
    assert not app.exception
    assert stats(app)["Attempts"] == "5"
    # AppTest exposes formatted option labels, which is why each run label ends
    # with its own run id.
    run_box = app.selectbox(key="historical_run")
    run_box.set_value(next(o for o in run_box.options if o.endswith("· old"))).run()
    assert stats(app)["Attempts"] == "2"
    assert stats(app)["Blocked"] == "2"

    app.selectbox(key="traffic_scope").set_value("Latest evaluation run").run()
    assert stats(app)["Attempts"] == "3"
    conn = connect()
    assert conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 5
    conn.close()
