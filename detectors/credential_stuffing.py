"""Credential signals derived exclusively from timestamp-bounded observed history."""
from __future__ import annotations

import config
from db.database import recent_history


def detect(event: dict, conn) -> tuple[float, list[str], dict]:
    ip_history = recent_history(conn, event, "ip_address", config.IP_WINDOW_SECONDS)
    device_history = recent_history(conn, event, "device_id", config.DEVICE_WINDOW_SECONDS)
    ip_rows = ip_history + [event] if event.get("ip_address") else []
    device_rows = device_history + [event] if event.get("device_id") else []
    attempts = len(ip_rows)
    failures = sum(row.get("login_success") is False or row.get("login_success") == 0 for row in ip_rows)
    ip_usernames = {row["username"] for row in ip_rows if row.get("username")}
    device_usernames = {row["username"] for row in device_rows if row.get("username")}
    device_observed = [row for row in device_rows if row.get("login_success") in (0, 1)]
    device_failed = [row for row in device_observed if row.get("login_success") == 0]
    device_failed_usernames = {row["username"] for row in device_failed if row.get("username")}
    device_failure_ratio = len(device_failed) / len(device_observed) if device_observed else 0.0
    device_failed_fanout = (
        len(device_failed_usernames) >= config.CRED_DEVICE_MIN_FAILED_ACCOUNTS
        and device_failure_ratio >= config.CRED_DEVICE_MIN_FAILURE_RATIO
    )
    streak = 0
    for row in reversed(ip_history):
        if row.get("login_success") is False or row.get("login_success") == 0:
            streak += 1
        else:
            break
    failure_then_success = bool(event.get("login_success") == 1 and streak >= config.FAILURE_STREAK_THRESHOLD)
    evidence = {
        "ip_attempts": attempts, "ip_failures": failures,
        "ip_distinct_usernames": len(ip_usernames),
        "device_distinct_usernames": len(device_usernames),
        "device_attempts": len(device_rows),
        "device_observed_login_results": len(device_observed),
        "device_failures": len(device_failed),
        "device_distinct_failed_usernames": len(device_failed_usernames),
        "device_failure_ratio": round(device_failure_ratio, 4),
        "device_distinct_ips": len({row["ip_address"] for row in device_rows if row.get("ip_address")}),
        "device_failed_account_fanout": device_failed_fanout,
        "preceding_ip_failure_streak": streak,
        "failure_then_success": failure_then_success,
        "ip_window_seconds": config.IP_WINDOW_SECONDS,
        "device_window_seconds": config.DEVICE_WINDOW_SECONDS,
        "history_scope": event.get("history_scope", "interactive"),
    }
    score, reasons = 0.0, []
    if attempts > config.IP_ATTEMPT_THRESHOLD:
        score += config.CRED_POINTS_IP_VELOCITY
        reasons.append(f"{attempts} login attempts from {event.get('ip_address')} in the last {config.IP_WINDOW_SECONDS} seconds")
    if failures > config.IP_FAILURE_THRESHOLD:
        score += config.CRED_POINTS_FAILURES
        reasons.append(f"{failures} failed logins from {event.get('ip_address')} in the last {config.IP_WINDOW_SECONDS} seconds")
    if len(ip_usernames) > config.IP_USERNAME_FANOUT_THRESHOLD:
        score += config.CRED_POINTS_IP_FANOUT
        reasons.append(f"IP {event.get('ip_address')} targeted {len(ip_usernames)} distinct usernames in {config.IP_WINDOW_SECONDS} seconds")
    if len(device_usernames) > config.DEVICE_USERNAME_FANOUT_THRESHOLD:
        score += config.CRED_POINTS_DEVICE_FANOUT
        reasons.append(f"Device {event.get('device_id')} targeted {len(device_usernames)} distinct usernames in {config.DEVICE_WINDOW_SECONDS // 60} minutes")
    if failure_then_success:
        score += config.CRED_POINTS_FAILURE_THEN_SUCCESS
        reasons.append(f"Successful login after {streak} consecutive recent failures from {event.get('ip_address')}")
    if device_failed_fanout:
        # A floor avoids repeatedly adding points for correlated fan-out signals.
        # Successful shared-device use and repeated mistakes on one account do
        # not meet this combination. IP rotation is observed, never required.
        score = max(score, config.CRED_DEVICE_FAILED_FANOUT_FLOOR)
        reasons.insert(0, f"Device {event.get('device_id')}: {len(device_failed_usernames)} accounts with failed logins, "
                       f"{len(device_failed)}/{len(device_observed)} attempts failed in {config.DEVICE_WINDOW_SECONDS // 60} minutes")
    if not reasons:
        reasons.append(f"Observed {attempts} IP attempts, {failures} failures and {len(device_usernames)} device usernames; no credential threshold exceeded")
    return min(100.0, score), reasons, evidence
