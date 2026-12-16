"""Explicit one-time download; all writes are inside the project cache."""
from __future__ import annotations

import argparse
import hashlib
import urllib.request

import config

URL = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Load cached weights without network access")
    args = parser.parse_args(argv)
    from detectors.face_verification import _load_models, _signature, _weights_path

    path = _weights_path().resolve()
    if not path.is_relative_to(config.PROJECT_ROOT.resolve()):
        parser.error("FaceNet cache must be inside this project")
    if not path.exists():
        if args.check_only:
            parser.error(f"Weights missing: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        print(f"Downloading official VGGFace2 weights into {path}", flush=True)
        try:
            with urllib.request.urlopen(URL, timeout=60) as response, temporary.open("wb") as destination:
                while chunk := response.read(1024 * 1024):
                    destination.write(chunk)
            temporary.replace(path)
        except Exception as exc:
            if temporary.exists():
                temporary.unlink()
            parser.exit(1, f"Download unavailable; safe UNAVAILABLE to STEP-UP fallback remains active. {exc}\n")
    _load_models.cache_clear()
    detector, resnet, error = _load_models(_signature())
    if error:
        parser.exit(1, f"Weights failed validation: {error}\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"Ready: MTCNN and VGGFace2 loaded on CPU. {path.stat().st_size:,} bytes; SHA-256 {digest}")
    print("Checkpoint is cached locally and must not be committed to normal Git. Similarity thresholds remain provisional.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
