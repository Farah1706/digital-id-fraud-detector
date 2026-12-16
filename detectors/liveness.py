"""Liveness risk adapter for active camera and explicit simulated paths."""
import config


def detect(event: dict, conn=None) -> tuple[float, list[str], dict]:
    state = str(event.get("liveness_state", "UNCERTAIN")).upper()
    mode = str(event.get("liveness_mode", "simulated_upload") or "simulated_upload")
    invalid = state not in {"PASS", "UNCERTAIN", "FAIL", "UNAVAILABLE"}
    if invalid:
        state = "UNCERTAIN"
    # An unavailable active camera is missing evidence, not evidence of fraud.
    risk = {"PASS": config.LIVENESS_PASS_RISK, "UNCERTAIN": config.LIVENESS_UNCERTAIN_RISK,
            "FAIL": config.LIVENESS_FAIL_RISK, "UNAVAILABLE": 0}[state]
    active = mode == "active_challenge"
    label = "ACTIVE challenge-response" if active else f"SIMULATED {mode.replace('_', ' ').upper()}"
    reason = event.get("liveness_reason")
    detail = f"Liveness {label}: {state}; configured risk {risk}/100"
    if reason:
        detail += f"; {reason}"
    evidence = {
        "state": state, "mode": mode, "simulated": not active, "risk": risk,
        "challenge": event.get("liveness_challenge"),
        "duration_ms": event.get("liveness_duration_ms", 0.0),
        "reason": reason, "invalid_state_normalized": invalid,
    }
    return float(risk), [detail], evidence
