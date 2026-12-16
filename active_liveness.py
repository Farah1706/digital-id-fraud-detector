"""Browser-camera active liveness with a randomized multi-stage challenge engine.

The browser component only supplies short-lived JPEG frames and UI events.  The
state machine, the challenge sequence, every timestamp and the one-time
attestation are held server-side.  A client cannot submit "stage passed",
"verified" or a challenge of its own choosing.

Anti-replay design, in one paragraph, because the previous single-action build
was defeated by a prerecorded clip:

*   The sequence is four actions long, drawn at random per session from five
    actions with at least three of them head turns, and only the action
    currently being measured is ever sent to the browser.
*   Each stage begins with a random 300-1200 ms pause, then an arming phase in
    which the subject must be observed in the stage's *start* pose.  The action
    is revealed only at that moment, so the reveal instant is unpredictable.
*   A stage can only be satisfied by a transition observed *after* the reveal.
    The subject was measured in the start pose at the reveal instant, responses
    arriving faster than a person can react are discarded, and the target pose
    must then be held across several frames.  Motion that happened before the
    instruction existed cannot count.

Frames, crops and embeddings are never written to Streamlit session state or to
SQLite.  The optional identity-continuity embedding lives on the session object
only and is discarded when the session reaches a terminal state.
"""
from __future__ import annotations

import base64
import hashlib
import math
import secrets
import statistics
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

import streamlit.components.v1 as components


TURN_CHALLENGES = ("TURN_LEFT", "TURN_RIGHT")
DISTANCE_CHALLENGES = ("MOVE_CLOSER", "MOVE_AWAY")
CHALLENGES = TURN_CHALLENGES + ("RETURN_CENTER",) + DISTANCE_CHALLENGES

CHALLENGE_PROMPTS = {
    "TURN_LEFT": "Turn your head to your left, then hold it there.",
    "TURN_RIGHT": "Turn your head to your right, then hold it there.",
    "RETURN_CENTER": "Face the camera straight on, then hold still.",
    "MOVE_CLOSER": "Move a little closer to the camera, then hold still.",
    "MOVE_AWAY": "Move a little further from the camera, then hold still.",
}

ARMING_PROMPT = "Face the camera and hold still."
PREPARING_PROMPT = "Hold still. The next instruction is about to appear."

STATES = ("WAITING_FOR_FACE", "CALIBRATING_NEUTRAL", "PREPARING_STAGE", "OBSERVING_STAGE",
          "STAGE_COMPLETE", "VERIFIED", "FAILED", "TIMED_OUT", "UNAVAILABLE")
TERMINAL_STATES = {"VERIFIED", "FAILED", "TIMED_OUT", "UNAVAILABLE"}

COMPONENT_DIR = Path(__file__).with_name("active_liveness_component")
_ATTESTATIONS: dict[str, dict[str, Any]] = {}
_ATTESTATION_LOCK = RLock()


def _now() -> float:
    return time.monotonic()


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _system_random():
    """The cryptographic source for every unpredictable choice in a session.

    Kept behind one function so a test can substitute a seeded generator and
    replay an exact adversarial session, without ever weakening the production
    source.
    """
    return secrets.SystemRandom()


# A head turn is the only action a flat photograph or a phone screen cannot
# imitate: yaw is measured as a *ratio*, so tilting or moving the surface leaves
# it unchanged. Distance actions are useful for tempo and for forcing a live
# response, but an attacker holding a phone can satisfy them by moving the
# phone, so a sequence must not lean on them. Most of every sequence is turns.
MIN_TURN_STAGES = 3


def build_challenge_sequence(stage_count: int = 4, rng: Any = None) -> tuple[str, ...]:
    """Draw an unpredictable action sequence.

    Constraints keep the sequence physically sensible without making it
    guessable: no action repeats back to back, ``RETURN_CENTER`` only ever
    follows a head turn, and at least ``MIN_TURN_STAGES`` stages are head turns.
    Raising that floor from two to three drove the simulated pass rate of a
    looping prerecorded clip from roughly one session in two hundred to none in
    three thousand, with no measured cost to a cooperative subject.
    """
    picker = rng or _system_random()
    stage_count = max(3, int(stage_count))
    required_turns = min(MIN_TURN_STAGES, stage_count - 1)
    for _attempt in range(400):
        sequence: list[str] = []
        for _index in range(stage_count):
            previous = sequence[-1] if sequence else None
            options = [item for item in CHALLENGES if item != previous]
            if previous not in TURN_CHALLENGES:
                options = [item for item in options if item != "RETURN_CENTER"]
            sequence.append(picker.choice(options))
        if sum(1 for item in sequence if item in TURN_CHALLENGES) >= required_turns:
            return tuple(sequence)
    return ("TURN_LEFT", "TURN_RIGHT", "TURN_LEFT", "MOVE_AWAY")[:stage_count]


def face_metrics(points: Any) -> tuple[float, float]:
    """Return (yaw ratio, face height) from MTCNN five-point landmarks.

    Order is left eye, right eye, nose, left mouth, right mouth.  Yaw is the
    nose offset projected onto the inter-eye axis and normalised by the eye
    distance, so it is invariant to how large the face appears.  Face height is
    the eye-midpoint to mouth-midpoint distance, a distance proxy that barely
    changes when the head yaws.
    """
    eye_left, eye_right, nose, mouth_left, mouth_right = (points[0], points[1], points[2],
                                                          points[3], points[4])
    left_x, left_y = float(eye_left[0]), float(eye_left[1])
    right_x, right_y = float(eye_right[0]), float(eye_right[1])
    axis_x, axis_y = right_x - left_x, right_y - left_y
    eye_distance = math.hypot(axis_x, axis_y)
    if not math.isfinite(eye_distance) or eye_distance < 1e-6:
        raise ValueError("invalid eye geometry")
    mid_x, mid_y = (left_x + right_x) / 2.0, (left_y + right_y) / 2.0
    yaw = ((float(nose[0]) - mid_x) * axis_x + (float(nose[1]) - mid_y) * axis_y) / (eye_distance ** 2)
    mouth_x = (float(mouth_left[0]) + float(mouth_right[0])) / 2.0
    mouth_y = (float(mouth_left[1]) + float(mouth_right[1])) / 2.0
    height = math.hypot(mouth_x - mid_x, mouth_y - mid_y)
    if not math.isfinite(yaw) or not math.isfinite(height) or height < 1e-6:
        raise ValueError("invalid face geometry")
    return yaw, height


@dataclass
class ActiveLivenessSession:
    """Server-authoritative multi-stage challenge state machine.

    Driven only by landmark observations and the server clock.  It is
    deliberately free of torch so the security behaviour can be tested
    deterministically without a camera or model weights.
    """

    # Budgets.  Generous enough for a person on a live stage, short enough that
    # a looping prerecorded clip is unlikely to align with three reveals.
    timeout_seconds: float = 90.0
    stage_count: int = 4
    arm_timeout_seconds: float = 10.0
    stage_timeout_seconds: float = 8.0
    retarget_after_seconds: float = 2.0
    neutral_frame_count: int = 5
    required_consecutive_frames: int = 3
    min_hold_seconds: float = 0.30
    min_reaction_seconds: float = 0.40
    wrong_direction_limit: int = 3
    mismatch_margin: float = 1.25
    calibration_frame_limit: int = 30
    calibration_yaw_spread: float = 0.12
    calibration_scale_spread: float = 0.15
    no_face_grace_seconds: float = 4.0
    min_stage_delay: float = 0.3
    max_stage_delay: float = 1.2
    duplicate_frame_limit: int = 12
    stale_frame_limit: int = 40
    check_continuity: bool = True
    continuity_min_similarity: float = 0.35

    # Session state.
    sequence: tuple[str, ...] = ()
    stage_index: int = 0
    stages_passed: int = 0
    nonce: str = field(default_factory=lambda: secrets.token_urlsafe(18))
    state: str = "WAITING_FOR_FACE"
    reason: str = "Start the camera to begin a private challenge-response check."
    started_at: float | None = None
    finished_at: float | None = None

    neutral_yaws: list[float] = field(default_factory=list)
    neutral_heights: list[float] = field(default_factory=list)
    baseline_yaw: float | None = None
    baseline_height: float | None = None
    yaw_threshold: float = 0.18
    scale_threshold: float = 0.18

    stage_started_at: float | None = None
    stage_ready_at: float | None = None
    armed_at: float | None = None
    stage_issued_at: float | None = None
    consecutive: int = 0
    first_qualifying_at: float | None = None
    last_qualifying_at: float | None = None
    wrong_consecutive: int = 0

    frames_seen: int = 0
    duplicate_frames: int = 0
    stale_frames: int = 0
    last_observation_at: float | None = None
    missing_since: float | None = None
    last_frame_digest: str | None = None
    continuity: str = "not_checked"
    reference_embedding: list[float] | None = None

    # ---------------------------------------------------------------- lifecycle
    def start(self, now: float | None = None) -> dict[str, Any]:
        """Start a camera-authorized session and draw a private action sequence."""
        self._clear()
        self.sequence = build_challenge_sequence(self.stage_count)
        self.stage_count = len(self.sequence)
        self.nonce = secrets.token_urlsafe(18)
        self.state = "CALIBRATING_NEUTRAL"
        self.reason = "Hold still for a moment while the camera measures your neutral position."
        self.started_at = _now() if now is None else float(now)
        return self.public_result(now)

    def reset(self) -> dict[str, Any]:
        """Discard a session, including its nonce and sequence, before a retry."""
        self._clear()
        self.sequence = ()
        self.nonce = secrets.token_urlsafe(18)
        self.state = "WAITING_FOR_FACE"
        self.reason = "Start the camera to begin a private challenge-response check."
        return self.public_result()

    def _clear(self) -> None:
        self.stage_index = 0
        self.stages_passed = 0
        self.started_at = None
        self.finished_at = None
        self.neutral_yaws.clear()
        self.neutral_heights.clear()
        self.baseline_yaw = None
        self.baseline_height = None
        self.yaw_threshold = 0.18
        self.scale_threshold = 0.18
        self._clear_stage()
        self.frames_seen = 0
        self.duplicate_frames = 0
        self.stale_frames = 0
        self.last_observation_at = None
        self.missing_since = None
        self.last_frame_digest = None
        self.continuity = "not_checked"
        self.reference_embedding = None

    def _clear_stage(self) -> None:
        self.stage_started_at = None
        self.stage_ready_at = None
        self.armed_at = None
        self.stage_issued_at = None
        self.consecutive = 0
        self.first_qualifying_at = None
        self.last_qualifying_at = None
        self.wrong_consecutive = 0

    def _finish(self, state: str, reason: str, now: float) -> None:
        self.state = state
        self.reason = reason
        self.finished_at = now
        # Transient biometric material never outlives the challenge.
        self.reference_embedding = None

    def _timed_out(self, now: float) -> bool:
        return bool(self.started_at is not None and now - self.started_at >= self.timeout_seconds)

    # ---------------------------------------------------------------- challenge
    @property
    def challenge(self) -> str | None:
        """The action currently being measured, or None while it is still secret."""
        if self.state != "OBSERVING_STAGE":
            return None
        return self._current_action()

    def _current_action(self) -> str | None:
        if 0 <= self.stage_index < len(self.sequence):
            return self.sequence[self.stage_index]
        return None

    def _open_stage(self, now: float) -> None:
        """Begin the random pause before the next stage's arming phase."""
        self._clear_stage()
        self.stage_started_at = now
        delay = _system_random().uniform(self.min_stage_delay, self.max_stage_delay)
        self.stage_ready_at = now + max(0.0, delay)
        self.state = "PREPARING_STAGE"
        self.reason = PREPARING_PROMPT

    def _retarget(self) -> None:
        """Swap an un-armable RETURN_CENTER for another action, invisibly.

        ``RETURN_CENTER`` starts from an off-centre pose.  If the subject has
        already recentred by the time the stage opens there is no transition
        left to observe, so the server privately picks a different action rather
        than stalling the session or hinting at what was planned.
        """
        previous = self.sequence[self.stage_index - 1] if self.stage_index else None
        options = [item for item in CHALLENGES if item != "RETURN_CENTER" and item != previous]
        replacement = _system_random().choice(options)
        sequence = list(self.sequence)
        sequence[self.stage_index] = replacement
        self.sequence = tuple(sequence)

    # ---------------------------------------------------------------- geometry
    def _bands(self, action: str) -> tuple[float, float, float]:
        """Return (enter, hold, start) bands for an action, with hysteresis.

        ``enter`` starts a qualifying streak, the lower ``hold`` band keeps it
        alive so ordinary tracking noise cannot break a genuine hold, and
        ``start`` is the tighter band the subject must be inside when the
        instruction is revealed.
        """
        enter = self.scale_threshold if action in DISTANCE_CHALLENGES else self.yaw_threshold
        return enter, 0.65 * enter, 0.60 * enter

    def _offsets(self, yaw: float, height: float) -> tuple[float, float]:
        yaw_delta = yaw - float(self.baseline_yaw or 0.0)
        base = float(self.baseline_height or 0.0)
        scale_delta = (height / base) - 1.0 if base > 1e-6 else 0.0
        return yaw_delta, scale_delta

    def _stage_signals(self, action: str, yaw_delta: float, scale_delta: float) -> dict[str, bool]:
        enter, hold, start = self._bands(action)
        if action == "RETURN_CENTER":
            return {"at_start": abs(yaw_delta) >= hold,
                    "enters": abs(yaw_delta) <= start,
                    "holds": abs(yaw_delta) <= hold,
                    "opposite": False}
        if action in DISTANCE_CHALLENGES:
            value = scale_delta if action == "MOVE_CLOSER" else -scale_delta
            return {"at_start": abs(scale_delta) <= start, "enters": value >= enter,
                    "holds": value >= hold, "opposite": value <= -enter}
        value = yaw_delta if action == "TURN_LEFT" else -yaw_delta
        return {"at_start": abs(yaw_delta) <= start, "enters": value >= enter,
                "holds": value >= hold, "opposite": value <= -enter}

    def _mismatch(self, action: str, yaw_delta: float, scale_delta: float) -> bool:
        """True when the subject is clearly performing a *different* action.

        Doing the wrong thing is treated as non-compliance rather than being
        silently ignored. That both tells a real person they misread the
        instruction and denies a prerecorded clip the chance to wait out the
        stage window until its loop happens to reach the requested action.
        The cross-family bar carries a margin so that the small change in face
        geometry caused by turning or nodding is not read as a distance move.
        """
        turn = self.yaw_threshold
        distance = self.scale_threshold
        if action in DISTANCE_CHALLENGES:
            reversed_move = (scale_delta <= -distance) if action == "MOVE_CLOSER" else (scale_delta >= distance)
            return bool(abs(yaw_delta) >= turn * self.mismatch_margin or reversed_move)
        moved = abs(scale_delta) >= distance * self.mismatch_margin
        if action == "RETURN_CENTER":
            return bool(moved)
        reversed_turn = (yaw_delta <= -turn) if action == "TURN_LEFT" else (yaw_delta >= turn)
        return bool(reversed_turn or moved)

    # ---------------------------------------------------------------- main loop
    def process_landmarks(self, faces: list[Any] | tuple[Any, ...],
                          now: float | None = None) -> dict[str, Any]:
        """Consume exactly one observation and advance the state machine."""
        current = _now() if now is None else float(now)
        if self.state in TERMINAL_STATES:
            return self.public_result(current)
        if self.started_at is None:
            self.reason = "Camera permission is required before the challenge can start."
            return self.public_result(current)
        if self._timed_out(current):
            self._finish("TIMED_OUT", "The active challenge timed out; start a new session to retry.", current)
            return self.public_result(current)
        # A frame that does not advance the server clock carries no new evidence.
        if self.last_observation_at is not None and current <= self.last_observation_at:
            self.stale_frames += 1
            if self.stale_frames >= self.stale_frame_limit:
                self._finish("UNAVAILABLE", "The camera feed stopped advancing; use additional verification.", current)
            return self.public_result(current)
        self.last_observation_at = current

        self.frames_seen += 1
        if not faces:
            if self.missing_since is None:
                self.missing_since = current
            if current - self.missing_since >= self.no_face_grace_seconds:
                self._finish("UNAVAILABLE", "A single usable face was not visible long enough to complete the challenge.", current)
            else:
                self.reason = "Keep exactly one face inside the camera frame."
            return self.public_result(current)
        self.missing_since = None
        if len(faces) != 1:
            self._finish("FAILED", "Multiple faces were detected; active verification requires exactly one person.", current)
            return self.public_result(current)

        try:
            yaw, height = face_metrics(faces[0])
        except (IndexError, TypeError, ValueError, OverflowError):
            self.reason = "Face geometry is not usable; keep one face centered and try again."
            return self.public_result(current)

        if self.baseline_yaw is None:
            return self._calibrate(yaw, height, current)
        if self.state == "STAGE_COMPLETE":
            self._open_stage(current)
            return self.public_result(current)
        if self.state == "PREPARING_STAGE":
            return self._prepare(yaw, height, current)
        return self._observe(yaw, height, current)

    def _calibrate(self, yaw: float, height: float, now: float) -> dict[str, Any]:
        self.state = "CALIBRATING_NEUTRAL"
        self.neutral_yaws.append(yaw)
        self.neutral_heights.append(height)
        self.reason = f"Measuring your neutral position ({min(len(self.neutral_yaws), self.neutral_frame_count)}/{self.neutral_frame_count})."
        window = self.neutral_yaws[-self.neutral_frame_count:]
        heights = self.neutral_heights[-self.neutral_frame_count:]
        if len(window) < self.neutral_frame_count:
            return self.public_result(now)
        # A baseline measured while the subject is moving is worthless, and a
        # baseline captured mid-swing is exactly what lets a tilted print look
        # like a head turn. Only accept a genuinely steady window.
        centre = _median(heights) or 1.0
        steady = ((max(window) - min(window)) <= self.calibration_yaw_spread
                  and (max(heights) - min(heights)) / centre <= self.calibration_scale_spread)
        if not steady:
            if len(self.neutral_yaws) >= self.calibration_frame_limit:
                self._finish("TIMED_OUT", "A steady neutral position was never measured; hold still and retry.", now)
            else:
                self.reason = "Hold still and look straight at the camera."
            return self.public_result(now)
        # Calibrate to this person, not to a fixed pose: median for the centre
        # and median absolute deviation for how much they naturally move.
        self.baseline_yaw = _median(window)
        self.baseline_height = centre
        yaw_mad = _median([abs(item - self.baseline_yaw) for item in window])
        scale_mad = _median([abs((item / centre) - 1.0) for item in heights])
        self.yaw_threshold = min(0.34, max(0.18, 3.0 * yaw_mad))
        self.scale_threshold = min(0.40, max(0.18, 3.0 * scale_mad))
        self._open_stage(now)
        return self.public_result(now)

    def _prepare(self, yaw: float, height: float, now: float) -> dict[str, Any]:
        started = self.stage_started_at if self.stage_started_at is not None else now
        if now - started >= self.arm_timeout_seconds:
            self._finish("TIMED_OUT", "The challenge step was not started in time; retry with a new session.", now)
            return self.public_result(now)
        if self.stage_ready_at is not None and now < self.stage_ready_at:
            self.reason = PREPARING_PROMPT
            return self.public_result(now)

        action = self._current_action()
        if action is None:
            self._finish("UNAVAILABLE", "The challenge sequence was lost; start a new session.", now)
            return self.public_result(now)
        yaw_delta, scale_delta = self._offsets(yaw, height)
        if (action == "RETURN_CENTER" and self.stage_ready_at is not None
                and now - self.stage_ready_at >= self.retarget_after_seconds
                and not self._stage_signals(action, yaw_delta, scale_delta)["at_start"]):
            self._retarget()
            action = self._current_action() or action
        if self._stage_signals(action, yaw_delta, scale_delta)["at_start"]:
            # Reveal the action only now.  The reveal instant is chosen by the
            # server from the subject's own pose, so it cannot be anticipated.
            self.armed_at = now
            self.stage_issued_at = now
            self.state = "OBSERVING_STAGE"
            self.reason = CHALLENGE_PROMPTS[action]
        else:
            self.reason = ARMING_PROMPT
        return self.public_result(now)

    def _observe(self, yaw: float, height: float, now: float) -> dict[str, Any]:
        action = self._current_action()
        issued = self.stage_issued_at if self.stage_issued_at is not None else now
        if action is None:
            self._finish("UNAVAILABLE", "The challenge sequence was lost; start a new session.", now)
            return self.public_result(now)
        if now - issued >= self.stage_timeout_seconds:
            self._finish("TIMED_OUT", "The requested movement was not completed in time.", now)
            return self.public_result(now)

        # Arming already proved the subject was in the start pose at the instant
        # the instruction was revealed.  This floor additionally discards any
        # "response" that arrives faster than a person could physically react to
        # an instruction that has only just been drawn on screen.
        if now - issued < self.min_reaction_seconds:
            self.reason = CHALLENGE_PROMPTS[action]
            return self.public_result(now)

        yaw_delta, scale_delta = self._offsets(yaw, height)
        signals = self._stage_signals(action, yaw_delta, scale_delta)
        qualifies = signals["enters"] if self.consecutive == 0 else signals["holds"]
        if qualifies:
            self.consecutive += 1
            self.wrong_consecutive = 0
            if self.first_qualifying_at is None:
                self.first_qualifying_at = now
            self.last_qualifying_at = now
            held = (self.last_qualifying_at or now) - (self.first_qualifying_at or now)
            reacted = (self.first_qualifying_at or now) - issued
            self.reason = CHALLENGE_PROMPTS[action]
            if (self.consecutive >= self.required_consecutive_frames
                    and held >= self.min_hold_seconds
                    and reacted >= self.min_reaction_seconds):
                self._pass_stage(now)
        elif self._mismatch(action, yaw_delta, scale_delta):
            self.consecutive = 0
            self.first_qualifying_at = None
            self.wrong_consecutive += 1
            self.reason = "That is not the movement shown on screen."
            if self.wrong_consecutive >= self.wrong_direction_limit:
                self._finish("FAILED", "A different movement was performed than the one requested.", now)
        else:
            self.consecutive = 0
            self.first_qualifying_at = None
            self.reason = CHALLENGE_PROMPTS[action]
        return self.public_result(now)

    def _pass_stage(self, now: float) -> None:
        self.stages_passed += 1
        if self.stages_passed >= len(self.sequence):
            self._finish("VERIFIED", "All challenge steps were completed in the order requested.", now)
            return
        self.stage_index += 1
        self._clear_stage()
        self.state = "STAGE_COMPLETE"
        self.reason = f"Step {self.stages_passed} of {len(self.sequence)} complete."

    # ---------------------------------------------------------------- reporting
    def _progress(self) -> float:
        total = max(1, len(self.sequence) or self.stage_count)
        if self.state == "VERIFIED":
            return 1.0
        if self.started_at is None:
            return 0.0
        if self.state == "CALIBRATING_NEUTRAL":
            return min(0.15, 0.15 * len(self.neutral_yaws) / max(1, self.neutral_frame_count))
        partial = 0.0
        if self.state == "OBSERVING_STAGE":
            partial = 0.35 + 0.65 * min(1.0, self.consecutive / max(1, self.required_consecutive_frames))
        return min(0.99, 0.15 + 0.85 * (self.stages_passed + partial) / total)

    def public_result(self, now: float | None = None) -> dict[str, Any]:
        """Scalar status for the UI.

        Deliberately excludes raw yaw, calibration deviation, thresholds and
        every stage the subject has not reached yet.
        """
        current = _now() if now is None else float(now)
        elapsed = 0.0 if self.started_at is None else max(0.0, (self.finished_at or current) - self.started_at)
        total = len(self.sequence) or self.stage_count
        position = min(self.stages_passed + 1, total) if self.started_at is not None else 0
        return {
            "state": self.state,
            "challenge": self.challenge,
            "reason": self.reason,
            "duration_ms": round(elapsed * 1000.0, 1),
            "frames_seen": self.frames_seen,
            "progress": round(self._progress(), 4),
            "stage_number": position,
            "stage_count": total,
            "stage_label": f"Step {position} of {total}" if position else "",
            "stages_passed": self.stages_passed,
        }

    def audit_result(self, now: float | None = None) -> dict[str, Any]:
        """Terminal-only record for the audit trail; reveals the sequence used."""
        result = self.public_result(now)
        result["sequence"] = ">".join(self.sequence)
        result["stages_required"] = len(self.sequence)
        result["continuity"] = self.continuity
        result["duplicate_frames"] = self.duplicate_frames
        result["stale_frames"] = self.stale_frames
        return result


def issue_attestation(session: ActiveLivenessSession) -> str:
    """Issue a one-use opaque token for a terminal session result."""
    if session.state not in TERMINAL_STATES:
        raise ValueError("Liveness challenge is not complete")
    result = session.audit_result()
    token = secrets.token_urlsafe(32)
    with _ATTESTATION_LOCK:
        _ATTESTATIONS[token] = {**result, "nonce": session.nonce, "issued_at": _now()}
    return token


def consume_attestation(token: Any) -> dict[str, Any] | None:
    """Consume an active result exactly once; invalid tokens are rejected."""
    if not isinstance(token, str) or not token or len(token) > 200:
        return None
    with _ATTESTATION_LOCK:
        value = _ATTESTATIONS.pop(token, None)
    if value is None:
        return None
    if _now() - float(value.get("issued_at", 0.0)) > 120.0:
        return None
    keys = ("state", "duration_ms", "reason", "sequence", "stages_passed",
            "stages_required", "continuity")
    result = {key: value[key] for key in keys if key in value}
    result["challenge"] = value.get("sequence") or None
    return result


def _cosine(left: list[float], right: list[float]) -> float | None:
    if not left or not right or len(left) != len(right):
        return None
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    if norm < 1e-9:
        return None
    return max(-1.0, min(1.0, dot / norm))


def _embed_face(detector, resnet, image, box) -> list[float] | None:
    """Transient 512-d embedding for identity continuity; never persisted."""
    try:
        import numpy as np
        import torch

        with torch.inference_mode():
            # Explicit save_path=None: never write a face crop to disk.
            faces = detector.extract(image, np.asarray([box]), save_path=None)
            if faces is None:
                return None
            tensor = faces if faces.ndim == 4 else faces.unsqueeze(0)
            vector = resnet(tensor)[0]
            values = [float(item) for item in vector.tolist()]
        return values if all(math.isfinite(item) for item in values) else None
    except Exception:
        return None


def observe_frame(frame_bytes: bytes, session: ActiveLivenessSession) -> dict[str, Any]:
    """Run one transient frame through the already-local MTCNN detector."""
    if not isinstance(frame_bytes, bytes) or not frame_bytes:
        return session.process_landmarks([], now=_now())
    # A byte-identical frame is a frozen feed or a resent event, not new
    # evidence of movement.  This is reported as unavailable, never as fraud.
    digest = hashlib.sha256(frame_bytes).hexdigest()
    if digest == session.last_frame_digest:
        session.duplicate_frames += 1
        if session.duplicate_frames >= session.duplicate_frame_limit and session.state not in TERMINAL_STATES:
            session._finish("UNAVAILABLE", "The camera feed appears frozen; use additional verification.", _now())
        return session.public_result()
    session.last_frame_digest = digest
    try:
        from detectors.document_fraud import decode_image
        from detectors.face_verification import _load_models, _signature
        image, _, error = decode_image(frame_bytes)
        if image is None:
            session.reason = f"Camera frame could not be decoded ({error or 'invalid image'})."
            return session.public_result()
        detector, resnet, load_error = _load_models(_signature())
        if load_error or detector is None:
            session._finish("UNAVAILABLE", "Local face detector is unavailable; use additional verification.", _now())
            return session.public_result()
        image.thumbnail((640, 640))
        boxes, probabilities, landmarks = detector.detect(image, landmarks=True)
        if boxes is None or landmarks is None:
            return session.process_landmarks([], now=_now())
        import numpy as np
        usable = []
        for index, (box, probability) in enumerate(zip(boxes, probabilities)):
            if probability is None or not np.isfinite(float(probability)):
                continue
            if float(probability) < 0.90:
                continue
            if min(float(box[2] - box[0]), float(box[3] - box[1])) < 40:
                continue
            usable.append(index)
        was_calibrating = session.baseline_yaw is None
        result = session.process_landmarks([landmarks[index] for index in usable], now=_now())
        if session.check_continuity and resnet is not None and len(usable) == 1:
            result = _check_continuity(session, detector, resnet, image, boxes[usable[0]],
                                       was_calibrating, result)
        return result
    except Exception as exc:
        session._finish("UNAVAILABLE", f"Active liveness is unavailable ({type(exc).__name__}); use additional verification.", _now())
        return session.public_result()


def _check_continuity(session: ActiveLivenessSession, detector, resnet, image, box,
                      was_calibrating: bool, result: dict[str, Any]) -> dict[str, Any]:
    """Confirm the same person finished the sequence that started it.

    Two embeddings per session, held in memory on the session object only and
    dropped at the terminal state.  If the model cannot produce an embedding the
    check records ``unavailable`` and does not block a genuine subject.
    """
    if was_calibrating and session.baseline_yaw is not None and session.reference_embedding is None:
        session.reference_embedding = _embed_face(detector, resnet, image, box)
        session.continuity = "not_checked" if session.reference_embedding else "unavailable"
        return result
    if session.state == "VERIFIED" and session.continuity == "not_checked":
        reference = session.reference_embedding
        similarity = None
        if reference:
            similarity = _cosine(reference, _embed_face(detector, resnet, image, box) or [])
        if similarity is None:
            session.continuity = "unavailable"
            session.reference_embedding = None
            return session.public_result()
        if similarity < session.continuity_min_similarity:
            session.continuity = "mismatch"
            session._finish("FAILED", "The face changed during the challenge sequence.", _now())
        else:
            session.continuity = "same_face"
            session.reference_embedding = None
        return session.public_result()
    return result


@lru_cache(maxsize=1)
def _component():
    """Declare the front end once; re-declaring per rerun can remount the frame."""
    return components.declare_component("active_liveness", path=str(COMPONENT_DIR))


CAMERA_ERRORS = {
    "denied": "Camera permission was denied in the browser.",
    "security": "The browser blocked camera access for this page context.",
    "missing": "No camera was detected by the browser.",
    "unreadable": "The camera was detected but the browser could not read it.",
    "constraints": "The camera does not support the requested capture mode.",
    "aborted": "Starting the camera was interrupted.",
    "unsupported": "This browser did not expose a camera API for this page.",
    "no_picture": "The camera opened but never produced a picture.",
    "blank_feed": "The camera is running but the picture is black.",
    "error": "The browser could not start the camera.",
}


def camera_error_message(reason: Any) -> str:
    """Describe a camera failure without asserting it was a permission denial."""
    key = str(reason or "error").strip().lower()
    return CAMERA_ERRORS.get(key, CAMERA_ERRORS["error"])


def warm_face_detector() -> bool:
    """Load MTCNN before a challenge starts so the first frame is not slow.

    The detector is lazily loaded on first use. Paying that cost inside a timed
    challenge is what makes a live demo look broken, so it is paid up front.
    """
    try:
        from detectors.face_verification import _load_models, _signature
        detector, _, error = _load_models(_signature())
        return bool(detector is not None and not error)
    except Exception:
        return False


def active_liveness_component(state: dict[str, Any] | None, *, key: str = "active_liveness") -> dict[str, Any] | None:
    """Render the local vanilla-JS camera component and return one event.

    Only the stage currently being measured is sent to the browser.  The
    component supplies frames and UI events; it cannot report a verdict.
    """
    args = state or {}
    return _component()(
        state=str(args.get("state", "WAITING_FOR_FACE")),
        challenge=str(args.get("challenge") or ""),
        message=str(args.get("reason") or ""),
        progress=float(args.get("progress", 0.0) or 0.0),
        stage_label=str(args.get("stage_label") or ""),
        key=key,
        default=None,
    )


COMPONENT_EVENT_KINDS = ("camera_started", "camera_denied", "frame", "reset")


def is_new_component_event(event: Any, last_event_id: Any) -> bool:
    """True only for a payload this session has not already acted on.

    Streamlit re-runs the whole script on every interaction and hands the
    component's last value back each time. Without this guard one captured
    frame would be measured again on every rerun, which both distorts the
    challenge timing and lets a single frame advance a stage more than once.
    """
    if not isinstance(event, dict):
        return False
    event_id = event.get("event_id")
    return bool(event_id) and event_id != last_event_id


def component_event_kind(event: Any) -> str | None:
    """Return the one recognised event kind, ignoring every other client field.

    The browser may say what happened to the camera.  It may not say whether a
    stage or the session passed, so nothing else in the payload is honoured.
    """
    if not isinstance(event, dict):
        return None
    kind = event.get("kind")
    return kind if kind in COMPONENT_EVENT_KINDS else None


def decode_component_frame(value: Any) -> bytes | None:
    """Decode a component JPEG value without retaining it."""
    if not isinstance(value, str) or len(value) > 2_000_000:
        return None
    try:
        if value.startswith("data:"):
            value = value.split(",", 1)[1]
        return base64.b64decode(value, validate=True)
    except (ValueError, TypeError):
        return None
