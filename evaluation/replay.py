"""Replay the SAME application pipeline, freeze validation, export auditable results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import config
from evaluation.metrics import evaluate
from simulator.traffic_generator import generate_traffic

ROOT = Path(__file__).resolve().parents[1]


def _portable_path(value: str | Path) -> str:
    """Return a deterministic project-relative path without host details."""
    path = Path(value)
    if path.is_absolute():
        try:
            relative = path.resolve().relative_to(ROOT.resolve())
            return relative.as_posix() or "."
        except ValueError:
            # External paths are not expected in a release snapshot. Keep their
            # identity without recording a developer machine path.
            digest = hashlib.sha256(str(path).replace("\\", "/").encode()).hexdigest()[:16]
            return f"external:{digest}:{path.name}"
    return str(value).replace("\\", "/")


def _project_relative(path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT.resolve()):
        raise ValueError("Evaluation artifact escaped the project folder")
    return resolved.relative_to(ROOT.resolve()).as_posix()


def _resolve_record_path(value: str | Path, run_id: str | None = None) -> Path | None:
    """Resolve new relative records and safely rebase old absolute records.

    Historical manifests used absolute paths. They are accepted only when the
    path has the expected ``outputs/<run-id>/<artifact>`` shape and the rebased
    target remains inside this project. Arbitrary external paths are rejected.
    """
    raw = Path(str(value))
    if not raw.is_absolute():
        candidate = (ROOT / raw).resolve()
    else:
        candidate = raw.resolve()
        if candidate.is_relative_to(ROOT.resolve()):
            return candidate
        parts = list(candidate.parts)
        lowered = [part.casefold() for part in parts]
        try:
            index = len(parts) - 1 - lowered[::-1].index("outputs")
        except ValueError:
            return None
        suffix = parts[index:]
        if len(suffix) < 3 or (run_id and suffix[1] != run_id):
            return None
        if not re.fullmatch(r"(?:validation|final-test)-[a-f0-9]{12}", suffix[1]):
            return None
        candidate = (ROOT.joinpath(*suffix)).resolve()
    if not candidate.is_relative_to(ROOT.resolve()):
        return None
    return candidate


def _output_root(output_dir: str | Path | None = None) -> Path:
    output = (Path(output_dir) if output_dir is not None else ROOT / "outputs").resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Evaluation artifacts must remain inside the project folder")
    return output


def _artifact_path(folder: Path, name: str) -> Path:
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Saved artifact path escaped its run folder")
    return path


def _runtime_versions() -> dict:
    versions = {}
    for name in ("streamlit", "Pillow", "numpy", "imagehash", "torch", "torchvision", "facenet-pytorch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def _jsonable(value):
    if isinstance(value, Path):
        return _portable_path(value)
    if isinstance(value, str):
        # Configuration historically stores paths as strings. Canonicalize
        # only absolute paths that are inside the release; ordinary labels,
        # URLs, and free text remain unchanged.
        try:
            candidate = Path(value)
            if candidate.is_absolute() and candidate.resolve().is_relative_to(ROOT.resolve()):
                return candidate.resolve().relative_to(ROOT.resolve()).as_posix() or "."
        except (OSError, ValueError):
            pass
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, set):
        return sorted((_jsonable(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    return str(value)


def config_snapshot() -> dict:
    """Include all uppercase configuration, with deterministic JSON encoding."""
    return {name: _jsonable(getattr(config, name)) for name in sorted(dir(config))
            if name.isupper() and not name.startswith("_")}


def _fingerprint(path: Path) -> dict:
    if not path.is_file():
        return {"path": _portable_path(path), "status": "unavailable", "sha256": None}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": _portable_path(path), "status": "present", "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def experiment_snapshot(face_required: bool = True) -> dict:
    paths = {str(ROOT / "model" / "resnet18_document.pt")}
    # Include configured weight paths, without triggering lazy loads/downloads.
    for name in dir(config):
        if name.isupper() and ("CHECKPOINT" in name or "WEIGHTS" in name or "MODEL_PATH" in name):
            candidate = getattr(config, name)
            if isinstance(candidate, (str, Path)) and str(candidate).lower().endswith((".pt", ".pth")):
                paths.add(str(candidate))
    face_cache = Path(getattr(config, "FACENET_CACHE_DIR", ROOT / ".cache" / "facenet"))
    if face_cache.is_dir():
        paths.update(str(p) for p in face_cache.rglob("*") if p.is_file() and p.suffix in {".pt", ".pth"})
    # Root modules that can influence a scored attempt are pinned alongside the
    # packages. active_liveness only runs on the interactive path, but the
    # snapshot should still record the code that can set a liveness state.
    sources = [ROOT / "config.py", ROOT / "pipeline.py", ROOT / "active_liveness.py",
               ROOT / "schema.sql", ROOT / "requirements.txt"]
    for package in ("detectors", "db", "simulator", "evaluation", "model"):
        sources.extend(sorted((ROOT / package).glob("*.py")))
    payload = {"configuration": config_snapshot(), "face_required": face_required,
               "model_fingerprints": [_fingerprint(Path(p)) for p in sorted(paths)],
               "source_fingerprints": [_fingerprint(p) for p in sources],
               "python_version": platform.python_version(), "package_versions": _runtime_versions(),
               "research_catalog": _fingerprint(config.SIDTD_REPLAY_CATALOG),
               "generator_version": "3.0", "scenario_size": 255 if config.REPLAY_RESEARCH_DOCUMENTS else 235}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return payload


def validate_frozen_configuration(output_dir: str | Path | None = None, *, face_required: bool = True) -> dict:
    output = _output_root(output_dir)
    frozen_file = output / "frozen_config.json"
    if not frozen_file.is_file():
        raise ValueError("Final-test requires frozen validation configuration. Run validation with --freeze first.")
    frozen = json.loads(frozen_file.read_text(encoding="utf-8"))
    current = experiment_snapshot(face_required)
    if frozen.get("snapshot", {}).get("sha256") != current["sha256"]:
        # Accept the shipped pre-portability snapshot only when canonicalizing
        # its own recorded project root produces the current digest. This does
        # not accept an arbitrary external artifact or disable validation.
        legacy = frozen.get("snapshot", {})
        configuration = legacy.get("configuration", {}) if isinstance(legacy, dict) else {}
        old_root = configuration.get("PROJECT_ROOT")
        if not old_root:
            raise ValueError("Configuration, model weights, or face-required mode changed after validation. Rerun validation and freeze before final-test; do not tune on final-test.")

        def canonicalize(value):
            if isinstance(value, dict):
                return {key: canonicalize(item) for key, item in value.items()}
            if isinstance(value, list):
                return [canonicalize(item) for item in value]
            if isinstance(value, str):
                try:
                    path = Path(value)
                    root = Path(old_root).resolve()
                    if path.is_absolute() and path.resolve().is_relative_to(root):
                        return path.resolve().relative_to(root).as_posix() or "."
                except (OSError, ValueError):
                    pass
            return value

        legacy_body = canonicalize({key: value for key, value in legacy.items() if key != "sha256"})
        legacy_digest = hashlib.sha256(json.dumps(legacy_body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if legacy_digest != current["sha256"]:
            raise ValueError("Configuration, model weights, or face-required mode changed after validation. Rerun validation and freeze before final-test; do not tune on final-test.")
    return frozen


def list_saved_runs(conn, output_dir: str | Path | None = None) -> list[dict]:
    """Read persisted run metadata, including runs exported to nested folders."""
    output = _output_root(output_dir) if output_dir is not None else None
    try:
        saved = conn.execute("SELECT run_id,metadata_json,artifacts_json FROM evaluation_runs ORDER BY created_utc DESC,rowid DESC").fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return []
        raise
    manifests = []
    for row in saved:
        try:
            manifest = json.loads(row["metadata_json"])
            artifacts = json.loads(row["artifacts_json"])
            if not isinstance(manifest, dict) or manifest.get("run_id") != row["run_id"]:
                continue
            artifact = _resolve_record_path(artifacts["manifest_json"], manifest.get("run_id"))
            if artifact is None or not artifact.is_file() or (output is not None and not artifact.is_relative_to(output)):
                continue
            manifests.append(manifest)
        except (KeyError, ValueError, TypeError):
            continue
    return manifests


def load_saved_run(conn, run_id: str, output_dir: str | Path | None = None) -> dict:
    """Reload a run after app restart; database audit records remain authoritative.

    A run whose audit rows were explicitly cleared cannot be presented as a full
    live result. Its immutable metric JSON remains available in the output folder.
    """
    if not isinstance(run_id, str) or not re.fullmatch(r"(?:validation|final-test)-[a-f0-9]{12}", run_id):
        raise ValueError("Invalid saved run ID")
    try:
        saved = conn.execute("SELECT metadata_json,metrics_json,artifacts_json FROM evaluation_runs WHERE run_id=?", (run_id,)).fetchone()
        if saved is None:
            raise ValueError("Saved run ID not found")
        metadata = json.loads(saved["metadata_json"])
        metrics = json.loads(saved["metrics_json"])
        artifacts = json.loads(saved["artifacts_json"])
        manifest_path = _resolve_record_path(artifacts["manifest_json"], run_id)
        if manifest_path is None:
            raise ValueError("Saved artifact path escaped the output folder")
        folder = manifest_path.parent
        output = _output_root(output_dir) if output_dir is not None else ROOT
        if folder.name != run_id or not folder.is_relative_to(output):
            raise ValueError("Saved run path escaped the output folder")
        for path in artifacts.values():
            resolved = _resolve_record_path(path, run_id)
            if resolved is None or not resolved.is_relative_to(folder):
                raise ValueError("Saved artifact path escaped its run folder")
        errors = metadata.get("errors", [])
        if metadata.get("error_count", 0) and "errors" not in metadata:
            errors = json.loads(_artifact_path(folder, "errors.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.OperationalError) as exc:
        raise ValueError(f"Saved run is unavailable or unreadable: {run_id}") from exc
    if not isinstance(metadata, dict) or metadata.get("run_id") != run_id or not isinstance(metrics, dict) or not isinstance(errors, list):
        raise ValueError("Saved run artifact structure is invalid")
    from db.database import list_attempts
    rows = sorted(list_attempts(conn, run_id=run_id, limit=100_000), key=lambda row: (row["timestamp"], row["attempt_id"]))
    if len(rows) != metadata.get("processed_count"):
        raise ValueError("Saved run audit records are missing or were cleared. The exported metrics remain available in the outputs folder.")
    return {"run_id": run_id, "rows": rows, "metrics": metrics,
            "artifacts": artifacts, "metadata": metadata, "errors": errors}


def _final_consumed(conn: sqlite3.Connection, frozen: dict) -> str | None:
    """Return any prior final run; this release keeps one final evidence set."""
    try:
        reservation = conn.execute("SELECT run_id FROM final_reservations WHERE slot=1").fetchone()
        if reservation:
            return reservation["run_id"]
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):
            raise
    try:
        saved = conn.execute("SELECT run_id,metadata_json FROM evaluation_runs WHERE split='final-test' ORDER BY rowid").fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise
    for row in saved:
        return row["run_id"]
    return None


def _reserve_final_slot(conn: sqlite3.Connection, run_id: str, frozen: dict) -> None:
    """Atomically consume the single final slot before any scoring begins."""
    conn.execute("""CREATE TABLE IF NOT EXISTS final_reservations (
        slot INTEGER PRIMARY KEY CHECK (slot=1), run_id TEXT NOT NULL,
        frozen_validation_run TEXT NOT NULL, reserved_utc TEXT NOT NULL)""")
    try:
        conn.execute("INSERT INTO final_reservations VALUES (1, ?, ?, ?)",
                     (run_id, frozen.get("run_id", ""), datetime.now(timezone.utc).isoformat()))
        conn.commit()
    except sqlite3.IntegrityError as exc:
        conn.rollback()
        existing = conn.execute("SELECT run_id FROM final_reservations WHERE slot=1").fetchone()
        prior = existing["run_id"] if existing else "an earlier final"
        raise ValueError(f"Final-test is already consumed ({prior}); this release retains one final evidence set and will not create another.") from exc


def _document_bytes(path) -> bytes | None:
    if not path:
        return None
    raw = Path(path)
    if not raw.is_absolute():
        raw = ROOT / raw
    resolved = raw.resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError("Replay document paths must remain inside the project folder")
    if resolved.stat().st_size > config.MAX_DOCUMENT_BYTES:
        raise ValueError("Replay document exceeds the configured upload byte limit")
    return resolved.read_bytes()


def replay(conn, split: str = "validation", *, face_required: bool = True,
           freeze: bool = False, events: list[dict] | None = None,
           output_dir: str | Path | None = None, progress_callback=None, final_seed: int | None = None) -> dict:
    """Process independent run IDs, preserve history and export JSON + CSV artifacts.

    Bad events are listed in ``errors`` and never silently removed from run
    accounting. Detector-handled invalid events remain normal persisted rows.
    """
    if split not in {"validation", "final-test"}:
        raise ValueError("split must be 'validation' or 'final-test'")
    if freeze and split != "validation":
        raise ValueError("Only validation traffic may freeze configuration")
    output = _output_root(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frozen = validate_frozen_configuration(output, face_required=face_required) if split == "final-test" else None
    if frozen is not None:
        consumed = _final_consumed(conn, frozen)
        if consumed:
            raise ValueError(f"Final-test is already consumed ({consumed}); this release retains one final evidence set and will not create another.")
    from pipeline import process_attempt

    starting_snapshot = experiment_snapshot(face_required)
    run_id = f"{split}-{uuid.uuid4().hex[:12]}"
    if frozen is not None:
        _reserve_final_slot(conn, run_id, frozen)
    seed = config.VALIDATION_SEED
    if split == 'final-test' and events is None:
        from evaluation.final_seed import reserve_seed
        seed = reserve_seed(final_seed, run_id, starting_snapshot['sha256'])
    source_events = generate_traffic(split, run_id, face_required=face_required, research_documents=config.REPLAY_RESEARCH_DOCUMENTS, seed=seed) if events is None else events
    # Exclude only run-local identifiers so identical seeded traffic has the
    # same input digest across repeated independent replay runs.
    canonical_inputs = [{key: value for key, value in source.items() if key not in {"attempt_id", "run_id", "history_scope"}}
                        if isinstance(source, dict) else source for source in source_events]
    input_digest = hashlib.sha256(json.dumps(canonical_inputs, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    rows, errors = [], []
    for index, source in enumerate(source_events):
        try:
            if not isinstance(source, dict):
                raise ValueError("Event must be a dictionary")
            event = dict(source)
            event.update(attempt_id=f"{run_id}-{index:04}", run_id=run_id,
                         history_scope=run_id, source="replay", face_required=face_required)
            path = event.get("document_path")
            raw = _document_bytes(path)
            from simulator.research_evidence import selfie_proxy, document_proxy
            raw = document_proxy(raw, event)
            selfie = selfie_proxy(event)
            row = process_attempt(event, conn, document_bytes=raw,
                                  document_name=Path(path).name if path else None,
                                  selfie_bytes=selfie)
            rows.append(dict(row))
        except Exception as exc:
            errors.append({"index": index, "error_type": type(exc).__name__, "message": str(exc)})
        if progress_callback is not None:
            progress_callback(index + 1, len(source_events))
    result_metrics = evaluate(rows)
    result_metrics["counts"]["submitted"] = len(source_events)
    result_metrics["counts"]["errors"] = len(errors)
    snapshot = experiment_snapshot(face_required)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    versions = _runtime_versions()
    metadata = {
        "run_id": run_id, "split": split, "created_utc": now,
        "seed": seed if events is None else None,
        "traffic_mode": "seeded-generator" if events is None else "custom-events",
        "input_sha256": input_digest,
        "processed_document_digest": hashlib.sha256(json.dumps([row.get("document_sha256") for row in rows]).encode()).hexdigest(),
        "face_required": face_required,
        "scenario_label": "Required face verification" if face_required else "Non-biometric authentication baseline — face verification not required",
        "snapshot": snapshot, "frozen_validation_run": frozen.get("run_id") if frozen else None,
        "snapshot_stable_during_run": starting_snapshot["sha256"] == snapshot["sha256"],
        "python_version": platform.python_version(), "package_versions": versions,
        "input_count": len(source_events), "processed_count": len(rows), "error_count": len(errors), "errors": errors,
        "document_source": "Compact release fixture package: held-out SIDTD documents with in-memory synthetic portrait proxies" if config.REPLAY_RESEARCH_DOCUMENTS and events is None else "Custom inputs or illustration baseline",
        "limitations": result_metrics["notes"],
    }
    run_dir = output / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    artifact_paths = {"metrics_json": run_dir / "metrics.json", "attempts_csv": run_dir / "attempts.csv",
                      "manifest_json": run_dir / "manifest.json", "errors_json": run_dir / "errors.json"}
    artifacts = {key: _project_relative(path) for key, path in artifact_paths.items()}
    # The persisted manifest is portable; the immediate Python result remains
    # convenient for local callers that want to open the files they just made.
    result_artifacts = {key: str(path) for key, path in artifact_paths.items()}
    for key, data in (("metrics_json", result_metrics), ("manifest_json", metadata), ("errors_json", errors)):
        artifact_paths[key].write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    fields = ["attempt_id", "timestamp", "run_id", "username", "ip_address", "device_id",
              "document_path", "document_sha256", "document_phash",
              "credential_score", "synthetic_score", "document_score", "face_similarity", "face_verdict",
              "face_risk", "liveness_risk", "biometric_score", "total_risk", "risk_decision", "decision",
              "face_required", "processing_ms", "attack_type", "attack_variant", "reasons"]
    with artifact_paths["attempts_csv"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items() if key in fields})
    conn.execute("""CREATE TABLE IF NOT EXISTS evaluation_runs (
        run_id TEXT PRIMARY KEY, split TEXT NOT NULL, created_utc TEXT NOT NULL,
        metadata_json TEXT NOT NULL, metrics_json TEXT NOT NULL, artifacts_json TEXT NOT NULL)""")
    conn.execute("INSERT INTO evaluation_runs VALUES (?, ?, ?, ?, ?, ?)",
                 (run_id, split, now, json.dumps(metadata), json.dumps(result_metrics), json.dumps(artifacts)))
    conn.commit()
    if (freeze or split == "final-test") and not metadata["snapshot_stable_during_run"]:
        raise ValueError("Source, configuration or model state changed during replay; this run cannot freeze validation or serve as final-test. Rerun after the files are stable.")
    if freeze:
        if errors:
            raise ValueError(f"Validation processed with {len(errors)} errors; configuration was not frozen. See {artifacts['errors_json']}")
        frozen_payload = {"run_id": run_id, "frozen_utc": now, "snapshot": snapshot,
                          "note": "Frozen after validation; final-test must not be used for threshold tuning."}
        frozen_path = output / "frozen_config.json"
        frozen_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")
        artifacts["frozen_config_json"] = _project_relative(frozen_path)
        result_artifacts["frozen_config_json"] = str(frozen_path)
    return {"run_id": run_id, "rows": rows, "metrics": result_metrics,
            "artifacts": result_artifacts, "metadata": metadata, "errors": errors}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "final-test"], default="validation")
    parser.add_argument("--freeze", action="store_true", help="Freeze configuration after successful validation")
    parser.add_argument('--final-seed', type=int, help='New once-only final replay seed; otherwise allocated automatically after freeze verification')
    parser.add_argument("--no-face-required", action="store_true", help="Explicit non-biometric authentication baseline; not complete identity verification")
    parser.add_argument("--database", help="SQLite path inside project (default config path)")
    parser.add_argument("--output-dir", help="Export/frozen-config folder inside project; use outputs/rules_baseline for a separate baseline")
    args = parser.parse_args(argv)
    if args.database and not Path(args.database).resolve().is_relative_to(ROOT):
        parser.error("Database path must remain inside the project folder")
    from db.database import connect
    conn = connect(args.database) if args.database else connect()
    try:
        result = replay(conn, args.split, freeze=args.freeze, face_required=not args.no_face_required, output_dir=args.output_dir, final_seed=args.final_seed)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2, ensure_ascii=False))
        return 1 if result["errors"] else 0
    except ValueError as exc:
        parser.exit(2, f"Replay refused: {exc}\n")
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
