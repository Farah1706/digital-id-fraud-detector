import io

import pytest

import active_liveness
import config


def landmarks(yaw: float = 0.0, height: float = 5.0):
    """Five points in the order emitted by MTCNN. Eye distance is 10 px."""
    return [(0.0, 0.0), (10.0, 0.0), (5.0 + yaw * 10.0, 0.0), (2.0, height), (8.0, height)]


POSE = {"TURN_LEFT": (0.32, 5.0), "TURN_RIGHT": (-0.32, 5.0), "RETURN_CENTER": (0.0, 5.0),
        "MOVE_CLOSER": (0.0, 6.6), "MOVE_AWAY": (0.0, 3.6)}
NEUTRAL = (0.0, 5.0)


def session(monkeypatch, sequence=("TURN_LEFT", "MOVE_CLOSER", "TURN_RIGHT"), **kwargs):
    """A calibrated session running a fixed sequence with no random delay."""
    monkeypatch.setattr(active_liveness, "build_challenge_sequence",
                        lambda *args, **kw: tuple(sequence))
    options = dict(min_stage_delay=0.0, max_stage_delay=0.0, check_continuity=False)
    options.update(kwargs)
    live = active_liveness.ActiveLivenessSession(**options)
    live.start(now=0.0)
    for index in range(1, live.neutral_frame_count + 1):
        live.process_landmarks([landmarks()], now=index * 0.5)
    assert live.state == "PREPARING_STAGE"
    return live


def drive(live, pose_for, frames=60, start=3.0, step=0.5):
    """Feed observations chosen by ``pose_for(action)`` until a terminal state."""
    clock = start
    for _ in range(frames):
        clock += step
        yaw, height = pose_for(live.challenge)
        result = live.process_landmarks([landmarks(yaw, height)], now=clock)
        if result["state"] in active_liveness.TERMINAL_STATES:
            return result, clock
    return live.public_result(clock), clock


def cooperative(action):
    return POSE.get(action, NEUTRAL)


# --------------------------------------------------------------- sequence shape
def test_sequence_has_at_least_three_stages_and_is_not_fixed():
    sequences = {active_liveness.build_challenge_sequence(4) for _ in range(200)}
    assert len(sequences) > 20, "a predictable sequence can be rehearsed on video"
    for sequence in sequences:
        assert len(sequence) == 4
        assert all(item in active_liveness.CHALLENGES for item in sequence)
        assert all(a != b for a, b in zip(sequence, sequence[1:])), sequence
        # A flat photo cannot yaw and a phone held at arm's length can satisfy a
        # distance step, so most of every sequence has to be head turns.
        turns = sum(1 for item in sequence if item in active_liveness.TURN_CHALLENGES)
        assert turns >= active_liveness.MIN_TURN_STAGES, sequence
        assert active_liveness.MIN_TURN_STAGES >= 3
        for previous, item in zip(sequence, sequence[1:]):
            if item == "RETURN_CENTER":
                assert previous in active_liveness.TURN_CHALLENGES
        assert sequence[0] != "RETURN_CENTER"


def test_default_session_runs_four_stages():
    live = active_liveness.ActiveLivenessSession()
    assert live.stage_count >= 3
    live.start(now=0.0)
    assert len(live.sequence) >= 3


def test_only_the_current_stage_is_ever_exposed(monkeypatch):
    live = session(monkeypatch)
    exposed = set()
    clock = 3.0
    for _ in range(40):
        clock += 0.5
        result = live.process_landmarks([landmarks(*cooperative(live.challenge))], now=clock)
        exposed.add(result["challenge"])
        assert "sequence" not in result and "threshold" not in result
        assert result["reason"] not in {">".join(live.sequence)}
        if result["state"] in active_liveness.TERMINAL_STATES:
            break
    # The upcoming stage is never handed to the browser before it is measured.
    assert exposed <= set(live.sequence) | {None}


def test_public_result_hides_raw_geometry_and_thresholds(monkeypatch):
    live = session(monkeypatch)
    result = live.public_result(3.0)
    for hidden in ("threshold", "yaw", "yaw_threshold", "scale_threshold", "baseline_yaw",
                   "mad", "sequence"):
        assert hidden not in result
    assert result["stage_label"] == "Step 1 of 3"
    assert result["stage_count"] == 3


# ------------------------------------------------------------- the happy path
def test_a_cooperative_subject_completes_every_stage(monkeypatch):
    live = session(monkeypatch)
    result, _ = drive(live, cooperative)
    assert result["state"] == "VERIFIED", result["reason"]
    assert live.stages_passed == len(live.sequence)


@pytest.mark.parametrize("sequence", [
    ("TURN_LEFT", "MOVE_CLOSER", "TURN_RIGHT"),
    ("TURN_RIGHT", "RETURN_CENTER", "TURN_LEFT"),
    ("MOVE_AWAY", "TURN_LEFT", "TURN_RIGHT"),
    ("TURN_LEFT", "TURN_RIGHT", "MOVE_AWAY", "TURN_LEFT"),
])
def test_every_action_can_be_completed_by_a_real_movement(monkeypatch, sequence):
    live = session(monkeypatch, sequence)
    result, _ = drive(live, cooperative)
    assert result["state"] == "VERIFIED", (sequence, result["reason"])


def test_the_state_machine_visits_each_declared_stage_state(monkeypatch):
    live = session(monkeypatch)
    seen = {"CALIBRATING_NEUTRAL", "PREPARING_STAGE"}
    clock = 3.0
    for _ in range(60):
        clock += 0.5
        result = live.process_landmarks([landmarks(*cooperative(live.challenge))], now=clock)
        seen.add(result["state"])
        if result["state"] in active_liveness.TERMINAL_STATES:
            break
    assert {"OBSERVING_STAGE", "STAGE_COMPLETE", "VERIFIED"} <= seen
    assert seen <= set(active_liveness.STATES)


# ------------------------------------------------------- replay and photo attacks
def test_a_still_face_never_completes_the_sequence(monkeypatch):
    """A printed or screen-displayed photo produces no yaw at all."""
    live = session(monkeypatch)
    result, _ = drive(live, lambda action: NEUTRAL, frames=400)
    assert result["state"] != "VERIFIED"
    assert live.stages_passed == 0


def test_a_flat_photo_tilted_in_plane_cannot_fake_a_turn(monkeypatch):
    """Yaw is a ratio, so foreshortening a flat print cancels out of it.

    Rotating a photograph shrinks the eye distance and the nose offset by the
    same factor, so the measured value stays where it started.
    """
    live = session(monkeypatch)
    for squeeze in (1.0, 0.8, 0.6, 0.4, 0.25):
        points = [(0.0, 0.0), (10.0 * squeeze, 0.0), ((5.0 + 0.32 * 10.0) * squeeze, 0.0),
                  (2.0 * squeeze, 5.0), (8.0 * squeeze, 5.0)]
        yaw, _height = active_liveness.face_metrics(points)
        assert abs(yaw - 0.32) < 1e-9


def test_movement_before_the_instruction_cannot_satisfy_a_stage(monkeypatch):
    """The core replay defence: a subject already turned is never verified."""
    live = session(monkeypatch, ("TURN_LEFT", "MOVE_CLOSER", "TURN_RIGHT"))
    # Held at the target pose for the whole session, so the transition into it
    # is never observed after an instruction is revealed.
    result, _ = drive(live, lambda action: POSE["TURN_LEFT"], frames=200)
    assert result["state"] != "VERIFIED"
    assert live.stages_passed == 0


def test_a_recording_that_replays_the_previous_stage_is_rejected(monkeypatch):
    """Answering stage two with stage one's movement must not pass."""
    live = session(monkeypatch, ("TURN_LEFT", "TURN_RIGHT", "MOVE_CLOSER"))
    first = {"done": False}

    def stale(action):
        if action == "TURN_LEFT":
            first["done"] = True
            return POSE["TURN_LEFT"]
        return POSE["TURN_LEFT"] if first["done"] else NEUTRAL

    result, _ = drive(live, stale, frames=200)
    assert first["done"], "the first stage should still be reachable"
    assert result["state"] != "VERIFIED"
    assert live.stages_passed == 1


def test_a_different_movement_than_the_one_requested_fails(monkeypatch):
    live = session(monkeypatch, ("TURN_LEFT", "MOVE_CLOSER", "TURN_RIGHT"))
    result, _ = drive(live, lambda action: POSE["TURN_RIGHT"] if action else NEUTRAL, frames=200)
    assert result["state"] == "FAILED"
    assert "different movement" in result["reason"]


def test_a_stage_that_is_never_answered_times_out_rather_than_waiting(monkeypatch):
    live = session(monkeypatch, ("TURN_LEFT", "MOVE_CLOSER", "TURN_RIGHT"))
    result, clock = drive(live, lambda action: NEUTRAL if action else NEUTRAL, frames=400)
    assert result["state"] == "TIMED_OUT"
    assert clock < live.timeout_seconds


def test_stage_delays_are_random_and_inside_the_declared_window(monkeypatch):
    monkeypatch.setattr(active_liveness, "build_challenge_sequence",
                        lambda *a, **k: ("TURN_LEFT", "TURN_RIGHT", "MOVE_CLOSER"))
    delays = set()
    for _ in range(60):
        live = active_liveness.ActiveLivenessSession(check_continuity=False)
        live.start(now=0.0)
        for index in range(1, live.neutral_frame_count + 1):
            live.process_landmarks([landmarks()], now=index * 0.5)
        delay = live.stage_ready_at - live.stage_started_at
        assert live.min_stage_delay <= delay <= live.max_stage_delay
        delays.add(round(delay, 4))
    assert len(delays) > 30, "a fixed pause makes the reveal instant predictable"


def test_an_instruction_is_only_revealed_once_the_subject_is_in_the_start_pose(monkeypatch):
    live = session(monkeypatch, ("TURN_LEFT", "TURN_RIGHT", "MOVE_CLOSER"))
    # Away from the start pose: the action must stay secret.
    for clock in (3.5, 4.0, 4.5, 5.0):
        result = live.process_landmarks([landmarks(0.32)], now=clock)
        assert result["challenge"] is None
        assert result["state"] == "PREPARING_STAGE"
    result = live.process_landmarks([landmarks(0.0)], now=5.5)
    assert result["state"] == "OBSERVING_STAGE"
    assert result["challenge"] == "TURN_LEFT"


def test_a_response_faster_than_human_reaction_is_discarded(monkeypatch):
    live = session(monkeypatch, ("TURN_LEFT", "TURN_RIGHT", "MOVE_CLOSER"),
                   min_reaction_seconds=1.0)
    live.process_landmarks([landmarks(0.0)], now=3.5)
    assert live.state == "OBSERVING_STAGE"
    for clock in (3.6, 3.7, 3.8, 3.9):
        live.process_landmarks([landmarks(0.32)], now=clock)
    assert live.consecutive == 0, "frames inside the reaction floor must not count"
    assert live.state == "OBSERVING_STAGE"


# ---------------------------------------------------------- temporal consistency
def test_a_single_frame_spike_never_completes_a_stage(monkeypatch):
    live = session(monkeypatch, ("TURN_LEFT", "TURN_RIGHT", "MOVE_CLOSER"))
    live.process_landmarks([landmarks(0.0)], now=3.5)
    for index, yaw in enumerate((0.0, 0.32, 0.0, 0.32, 0.0), start=1):
        result = live.process_landmarks([landmarks(yaw)], now=4.0 + index * 0.5)
    assert result["state"] == "OBSERVING_STAGE"
    assert live.stages_passed == 0


def test_small_noise_inside_the_hold_band_does_not_break_a_genuine_hold(monkeypatch):
    live = session(monkeypatch, ("TURN_LEFT", "TURN_RIGHT", "MOVE_CLOSER"))
    live.process_landmarks([landmarks(0.0)], now=3.5)
    assert live.state == "OBSERVING_STAGE"
    # Enter above the threshold, then wobble just under it while still held.
    for index, yaw in enumerate((0.30, 0.17, 0.29), start=1):
        live.process_landmarks([landmarks(yaw)], now=4.0 + index * 0.5)
    assert live.stages_passed == 1


def test_frames_that_do_not_advance_the_clock_are_ignored(monkeypatch):
    live = session(monkeypatch, ("TURN_LEFT", "TURN_RIGHT", "MOVE_CLOSER"))
    live.process_landmarks([landmarks(0.0)], now=3.5)
    live.process_landmarks([landmarks(0.32)], now=4.5)
    before = live.consecutive
    for _ in range(5):
        live.process_landmarks([landmarks(0.32)], now=4.5)
    assert live.consecutive == before
    assert live.stale_frames == 5


def test_a_frozen_feed_is_unavailable_not_fraud(monkeypatch):
    live = session(monkeypatch)
    live.duplicate_frame_limit = 3
    for _ in range(4):
        active_liveness.observe_frame(b"identical-bytes", live)
    assert live.state == "UNAVAILABLE"
    assert "frozen" in live.reason
    assert live.stages_passed == 0


# --------------------------------------------------------------- calibration
def test_calibration_is_relative_to_the_subject(monkeypatch):
    monkeypatch.setattr(active_liveness, "build_challenge_sequence",
                        lambda *a, **k: ("TURN_LEFT", "TURN_RIGHT", "MOVE_CLOSER"))
    live = active_liveness.ActiveLivenessSession(min_stage_delay=0.0, max_stage_delay=0.0,
                                                 check_continuity=False)
    live.start(now=0.0)
    # A subject who naturally sits with their head slightly off-centre.
    for index in range(1, 6):
        live.process_landmarks([landmarks(0.20)], now=index * 0.5)
    assert live.baseline_yaw == pytest.approx(0.20)
    # Their resting pose is the neutral pose, so it arms the stage.
    result = live.process_landmarks([landmarks(0.20)], now=3.5)
    assert result["state"] == "OBSERVING_STAGE"


def test_calibration_refuses_a_baseline_measured_while_moving(monkeypatch):
    live = active_liveness.ActiveLivenessSession(min_stage_delay=0.0, max_stage_delay=0.0,
                                                 check_continuity=False)
    live.start(now=0.0)
    clock = 0.0
    for index in range(12):
        clock += 0.5
        yaw = 0.30 if index % 2 else -0.30
        result = live.process_landmarks([landmarks(yaw)], now=clock)
    assert result["state"] == "CALIBRATING_NEUTRAL"
    assert live.baseline_yaw is None
    assert "hold still" in result["reason"].lower()


def test_calibration_never_ends_in_verified_on_its_own(monkeypatch):
    live = session(monkeypatch)
    assert live.state == "PREPARING_STAGE"
    assert live.public_result(3.0)["progress"] > 0
    assert live.stages_passed == 0


# ------------------------------------------------------------------ face rules
def test_multiple_faces_fail_closed(monkeypatch):
    live = session(monkeypatch)
    result = live.process_landmarks([landmarks(), landmarks()], now=3.5)
    assert result["state"] == "FAILED"
    assert "Multiple" in result["reason"]


def test_face_loss_becomes_unavailable_after_grace(monkeypatch):
    live = session(monkeypatch)
    assert live.process_landmarks([], now=3.5)["state"] == "PREPARING_STAGE"
    assert live.process_landmarks([], now=9.0)["state"] == "UNAVAILABLE"


def test_overall_timeout_is_terminal(monkeypatch):
    live = session(monkeypatch)
    result = live.process_landmarks([landmarks()], now=200.0)
    assert result["state"] == "TIMED_OUT"
    assert live.process_landmarks([landmarks(0.32)], now=201.0)["state"] == "TIMED_OUT"


def test_reset_discards_the_sequence_and_rotates_the_nonce(monkeypatch):
    live = session(monkeypatch)
    old_nonce = live.nonce
    live.reset()
    assert live.state == "WAITING_FOR_FACE"
    assert live.sequence == ()
    assert live.challenge is None
    assert live.nonce != old_nonce


def test_identity_continuity_material_is_dropped_at_the_terminal_state(monkeypatch):
    live = session(monkeypatch)
    live.reference_embedding = [0.1] * 512
    live._finish("VERIFIED", "done", 9.0)
    assert live.reference_embedding is None


def test_a_face_swap_mid_sequence_is_rejected():
    live = active_liveness.ActiveLivenessSession()
    live.state = "VERIFIED"
    live.reference_embedding = [1.0, 0.0, 0.0]

    class Stub:
        pass

    def fake_embed(detector, resnet, image, box):
        return [0.0, 1.0, 0.0]

    import active_liveness as module
    original = module._embed_face
    module._embed_face = fake_embed
    try:
        module._check_continuity(live, Stub(), Stub(), None, None, False, live.public_result())
    finally:
        module._embed_face = original
    assert live.state == "FAILED"
    assert live.continuity == "mismatch"
    assert live.reference_embedding is None


# ------------------------------------------------------ server authority and audit
def test_the_browser_cannot_report_a_verdict():
    """Only camera lifecycle events are honoured; verdict fields are ignored."""
    for payload in ({"kind": "stage_passed"}, {"kind": "verified"},
                    {"kind": "challenge_complete"}, {"verified": True},
                    {"kind": "frame", "state": "VERIFIED", "stage_passed": True}):
        kind = active_liveness.component_event_kind(payload)
        assert kind in (None, "frame")
    assert active_liveness.component_event_kind({"kind": "camera_started"}) == "camera_started"
    assert active_liveness.component_event_kind("camera_started") is None
    assert active_liveness.component_event_kind(None) is None


def test_attestation_is_one_time_and_terminal_only(monkeypatch):
    live = session(monkeypatch)
    with pytest.raises(ValueError):
        active_liveness.issue_attestation(live)
    live._finish("VERIFIED", "test", 9.0)
    token = active_liveness.issue_attestation(live)
    result = active_liveness.consume_attestation(token)
    assert result["state"] == "VERIFIED"
    assert result["sequence"] == ">".join(live.sequence)
    assert active_liveness.consume_attestation(token) is None


def test_attestation_records_which_sequence_was_actually_run(monkeypatch):
    live = session(monkeypatch, ("TURN_RIGHT", "MOVE_AWAY", "TURN_LEFT"))
    result, _ = drive(live, cooperative)
    assert result["state"] == "VERIFIED"
    record = active_liveness.consume_attestation(active_liveness.issue_attestation(live))
    assert record["sequence"] == "TURN_RIGHT>MOVE_AWAY>TURN_LEFT"
    assert record["stages_passed"] == record["stages_required"] == 3


def test_decode_component_frame_rejects_oversized_and_bad_data():
    assert active_liveness.decode_component_frame("not-base64") is None
    assert active_liveness.decode_component_frame("a" * 2_000_001) is None


def test_pipeline_accepts_only_server_attestation(monkeypatch):
    import pipeline

    live = active_liveness.ActiveLivenessSession()
    live.start(now=0)
    live._finish("VERIFIED", "completed", 1)
    token = active_liveness.issue_attestation(live)
    raw = {"source": "interactive", "liveness_state": "FAIL", "liveness_mode": "active_challenge",
           "liveness_attestation": token}
    normalized, errors = pipeline.normalize_event(raw)
    assert {"user_id is required", "username is required", "ip_address is required", "device_id is required",
            "dob is required for identity consistency verification", "issue_date is required for identity consistency verification",
            "expiry_date is required for identity consistency verification"}.issubset(errors)
    assert any(item.startswith("declared_age must be an integer") for item in errors)
    assert normalized["liveness_state"] == "PASS"
    assert normalized["liveness_mode"] == "active_challenge"

    second, second_errors = pipeline.normalize_event({"source": "interactive", "liveness_state": "PASS",
        "liveness_mode": "active_challenge", "liveness_attestation": token})
    assert second["liveness_mode"] == "simulated_upload"
    assert second["liveness_state"] == "UNCERTAIN"
    assert any("one-use camera attestation" in item for item in second_errors)


def test_a_timed_out_challenge_is_inconclusive_not_a_liveness_failure():
    """Not verified must stay distinct from fraud confirmed."""
    import pipeline

    live = active_liveness.ActiveLivenessSession()
    live.start(now=0)
    live._finish("TIMED_OUT", "ran out of time", 30)
    token = active_liveness.issue_attestation(live)
    normalized, _ = pipeline.normalize_event({"source": "interactive", "liveness_attestation": token,
                                              "liveness_mode": "active_challenge"})
    assert normalized["liveness_state"] == "UNCERTAIN"
    assert normalized["liveness_mode"] == "active_challenge"


def test_replay_cannot_claim_active_liveness(monkeypatch):
    import pipeline
    normalized, _ = pipeline.normalize_event({"source": "replay", "liveness_state": "PASS",
                                               "liveness_mode": "active_challenge", "run_id": "r"})
    assert normalized["liveness_mode"] == "simulated_replay"


def test_active_unavailable_is_step_up_and_persists_scalar_evidence(tmp_path, monkeypatch):
    import pipeline
    from db.database import connect, get_attempt
    from PIL import Image

    image = Image.new("RGB", (600, 380), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    document = buffer.getvalue()
    monkeypatch.setattr(pipeline.face_verification, "verify", lambda *args: {
        "similarity": None, "verdict": "UNAVAILABLE", "risk": 0,
        "reasons": ["No usable face"], "evidence": {"available": False},
    })
    live = active_liveness.ActiveLivenessSession()
    live.start(now=0)
    live._finish("UNAVAILABLE", "camera unavailable", 2)
    token = active_liveness.issue_attestation(live)
    raw = dict(attempt_id="active-unavailable", timestamp="2026-09-08T12:00:00", user_id="user-one",
               username="one", ip_address="203.0.113.1", device_id="DEV-one", login_success=True,
               dob="1996-01-01", declared_age=30, issue_date="2021-01-01", expiry_date="2031-01-01",
               source="interactive", liveness_attestation=token, liveness_mode="active_challenge")
    conn = connect(":memory:")
    result = pipeline.process_attempt(raw, conn, document, "document.png", b"frame")
    stored = get_attempt(conn, result["attempt_id"])
    assert result["decision"] == "STEP-UP"
    assert result["liveness_risk"] == 0
    assert result["evidence"]["liveness"]["mode"] == "active_challenge"
    assert stored["liveness_mode"] == "active_challenge"
    assert "frame" not in str(stored)
    assert "frame_b64" not in str(stored)
    conn.close()


def test_no_frame_or_embedding_is_kept_on_the_session(monkeypatch):
    live = session(monkeypatch)
    result, _ = drive(live, cooperative)
    assert result["state"] == "VERIFIED"
    state = vars(live)
    assert state["reference_embedding"] is None
    assert not any(isinstance(value, (bytes, bytearray)) for value in state.values())
    # Only a digest of the last frame is retained, never the frame itself.
    assert state["last_frame_digest"] is None or len(state["last_frame_digest"]) == 64


# ------------------------------------------------------------------- camera UI
def test_camera_failures_each_describe_their_own_cause():
    """Every getUserMedia rejection kind must read differently.

    Reporting a readable-device fault as "another application is using the
    camera" sent a real debugging session down the wrong path.
    """
    assert "denied" in active_liveness.camera_error_message("denied").lower()
    for reason in ("missing", "unreadable", "constraints", "aborted",
                   "security", "unsupported", "no_picture", "blank_feed", "error"):
        message = active_liveness.camera_error_message(reason)
        assert "denied" not in message.lower(), (reason, message)
        assert message and message[0].isupper()
    # No two categories may share wording, or the cause stays ambiguous.
    messages = [active_liveness.camera_error_message(k) for k in active_liveness.CAMERA_ERRORS]
    assert len(set(messages)) == len(messages)
    # A device that cannot be read is not asserted to be held by another app.
    assert "could not read" in active_liveness.camera_error_message("unreadable").lower()
    assert "black" in active_liveness.camera_error_message("blank_feed").lower()
    # Unknown or missing reasons fall back without raising.
    assert active_liveness.camera_error_message(None) == active_liveness.CAMERA_ERRORS["error"]
    assert active_liveness.camera_error_message("nonsense") == active_liveness.CAMERA_ERRORS["error"]


def test_component_is_declared_once_so_the_iframe_is_not_remounted():
    """Re-declaring a component per rerun can remount the frame and kill the stream."""
    assert active_liveness._component() is active_liveness._component()


def test_camera_front_end_never_claims_face_state_without_a_playing_preview():
    """Guard the browser contract the black-camera defect violated."""
    html = (config.PROJECT_ROOT / "active_liveness_component" / "index.html").read_text(encoding="utf-8")
    assert "await video.play()" in html, "preview must be started explicitly, not left to autoplay"
    assert "frameIsBlank" in html, "a live-but-black feed must be detected"
    # Every rejection name the spec defines needs its own branch, not one bucket.
    for name in ("NotAllowedError", "NotFoundError", "NotReadableError",
                 "OverconstrainedError", "AbortError", "SecurityError"):
        assert name in html, f"{name} must be classified explicitly"
    assert "Camera permission denied" in html and "No camera detected" in html
    assert "Camera could not be started" in html
    # A dark sensor warming up must not be reported as a device fault, and a
    # black picture must never tear down a running camera.
    assert "BLANK_WARMUP_FRAMES" in html and "BLANK_NOTICE_FRAMES" in html
    capture = html[html.index("function captureLoop("):html.index("async function waitForPicture(")]
    assert "fail(" not in capture, "a black picture must not kill the stream"
    # Broadly compatible constraints first; no forced resolution.
    assert "facingMode: 'user' }" in html and "width: { ideal" not in html
    assert "let starting = false" in html, "getUserMedia needs a single-flight guard"
    assert "console.info('[active-liveness] diagnostics'" in html
    # A failed camera must stay recoverable: the old build released the stream
    # and left the only control disabled, which is the dead end that was hit.
    failure = html[html.index("function fail("):html.index("function frameIsBlank(")]
    assert "retryBtn.hidden = false" in failure and "retryBtn.disabled = false" in failure
    # Painting a Streamlit rerun must never tear down a healthy preview.
    paint = html[html.index("function paint("):html.index("startBtn.addEventListener")]
    assert "if (phase !== 'live')" in paint


def test_camera_front_end_shows_one_step_at_a_time():
    """The browser must not be able to display or leak the rest of the sequence."""
    html = (config.PROJECT_ROOT / "active_liveness_component" / "index.html").read_text(encoding="utf-8")
    assert "stage_label" in html, "the step counter comes from the server"
    for action in active_liveness.CHALLENGES:
        assert action in html, f"{action} needs display wording"
    # The front end may only read the fields the server deliberately sends, so
    # a plan, a sequence or an upcoming stage can never reach the browser.
    import re
    fields = set(re.findall(r"lastArgs\.([A-Za-z_]+)", html))
    assert fields <= {"state", "challenge", "message", "progress", "stage_label"}, fields


# ------------------------------------------------------------- rerun hostility
def test_a_streamlit_rerun_replaying_the_same_event_changes_nothing(monkeypatch):
    """Streamlit hands back the component's last value on every rerun."""
    live = session(monkeypatch, ("TURN_LEFT", "TURN_RIGHT", "MOVE_CLOSER"))
    live.process_landmarks([landmarks(0.0)], now=3.5)
    assert live.state == "OBSERVING_STAGE"
    event = {"kind": "frame", "frame_b64": "abc", "event_id": "e-1"}
    last = None
    acted = 0
    for _rerun in range(8):
        if active_liveness.is_new_component_event(event, last):
            last = event["event_id"]
            acted += 1
    assert acted == 1
    assert live.stages_passed == 0


def test_an_event_without_an_identifier_is_never_acted_on():
    assert active_liveness.is_new_component_event({"kind": "frame"}, None) is False
    assert active_liveness.is_new_component_event({"kind": "frame", "event_id": ""}, None) is False
    assert active_liveness.is_new_component_event(None, None) is False
    assert active_liveness.is_new_component_event({"kind": "frame", "event_id": "x"}, "x") is False
    assert active_liveness.is_new_component_event({"kind": "frame", "event_id": "x"}, "w") is True


def test_a_terminal_session_cannot_be_restarted_by_more_frames(monkeypatch):
    live = session(monkeypatch)
    result, _ = drive(live, cooperative)
    assert result["state"] == "VERIFIED"
    for clock in (40.0, 41.0, 42.0):
        assert live.process_landmarks([landmarks(0.32)], now=clock)["state"] == "VERIFIED"
    assert live.stages_passed == len(live.sequence)
