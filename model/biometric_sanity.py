"""Synthetic portrait threshold sanity check; never production calibration.

Input: data/synthetic_portraits/<fictional_identity>/*.png (or JPEG/WebP).
Only use portraits known to be synthetic. Same-identity pairs are controlled
resave, resize and brightness transformations. Different-identity pairs use
separate fictional identity folders. All transformations and crops stay in RAM.
"""
from __future__ import annotations

import argparse
import io
import itertools
import json
import os
from pathlib import Path

import numpy as np
from PIL import ImageEnhance

import config
from detectors.document_fraud import decode_image
from detectors.face_verification import verify
from model.dataset import project_path


def _bytes(image, format="PNG", **kwargs):
    buffer = io.BytesIO()
    image.save(buffer, format=format, **kwargs)
    return buffer.getvalue()


def controlled_variants(content):
    image, _, error = decode_image(content)
    if image is None:
        return [], error
    width, height = image.size
    return [("JPEG quality 85", _bytes(image, "JPEG", quality=85)),
            ("Resize to 80 percent", _bytes(image.resize((max(1, int(width * 0.8)), max(1, int(height * 0.8)))))),
            ("Brightness ×1.08", _bytes(ImageEnhance.Brightness(image).enhance(1.08)))], None


def run_sanity(portraits_dir, output_dir=None):
    directory = project_path(portraits_dir)
    output = project_path(output_dir or config.OUTPUT_DIR / "biometric_sanity")
    output.mkdir(parents=True, exist_ok=True)
    note = "Synthetic transformation sanity check only. Not production biometric calibration, not representative real selfie-to-ID testing. Threshold remains provisional."
    identities = []
    if directory.is_dir():
        for folder in sorted(path for path in directory.iterdir() if path.is_dir()):
            images = sorted(path for path in folder.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
            if images:
                file = project_path(images[0])
                if file.stat().st_size <= config.MAX_DOCUMENT_BYTES:
                    identities.append((folder.name, file.read_bytes()))
    pairs, unavailable = [], []
    for identity, content in identities:
        variants, error = controlled_variants(content)
        if error:
            unavailable.append({"identity": identity, "reason": error})
        for transform, variant in variants:
            result = verify(content, variant)
            item = {"kind": "same_identity_synthetic_transform", "pair": [identity, identity], "transformation": transform,
                    "similarity": result["similarity"], "verdict": result["verdict"]}
            if result["similarity"] is None:
                unavailable.append({**item, "reason": result["reasons"][0]})
            else:
                pairs.append(item)
    for (left, left_bytes), (right, right_bytes) in itertools.combinations(identities, 2):
        result = verify(left_bytes, right_bytes)
        item = {"kind": "different_identity_synthetic", "pair": [left, right], "transformation": "none",
                "similarity": result["similarity"], "verdict": result["verdict"]}
        if result["similarity"] is None:
            unavailable.append({**item, "reason": result["reasons"][0]})
        else:
            pairs.append(item)
    same = [item["similarity"] for item in pairs if item["kind"] == "same_identity_synthetic_transform"]
    different = [item["similarity"] for item in pairs if item["kind"] == "different_identity_synthetic"]
    report = {"status": "Complete" if same and different else "Unavailable", "scope": note,
              "synthetic_identities": len(identities), "provisional_match_threshold": config.FACE_MATCH_THRESHOLD,
              "provisional_review_threshold": config.FACE_REVIEW_THRESHOLD, "pairs": pairs, "unavailable_pairs": unavailable,
              "same_identity": {"count": len(same), "mean": float(np.mean(same)) if same else None},
              "different_identity": {"count": len(different), "mean": float(np.mean(different)) if different else None},
              "manual_setup": "Provide at least two distinct, known-synthetic photorealistic identity folders; cartoon placeholders may have no detectable face."}
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if same and different:
        os.environ["MPLCONFIGDIR"] = str(config.CACHE_DIR / "matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        bins = np.linspace(-1, 1, 21)
        axis.hist(same, bins=bins, alpha=0.65, color="#1a6a62", label=f"Same synthetic identity ({len(same)})")
        axis.hist(different, bins=bins, alpha=0.65, color="#a95446", label=f"Different synthetic identities ({len(different)})")
        axis.axvline(config.FACE_MATCH_THRESHOLD, color="#252f3d", linestyle="--", label=f"Provisional match ≥{config.FACE_MATCH_THRESHOLD:.2f}")
        axis.set(xlabel="FaceNet cosine similarity", ylabel="Pair count", title="Synthetic portrait sanity check — provisional threshold", xlim=(-1, 1))
        axis.legend(fontsize=8)
        figure.savefig(output / "similarity_distributions.png", dpi=160)
        plt.close(figure)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portraits", default="data/synthetic_portraits")
    parser.add_argument("--output", default=str(config.OUTPUT_DIR / "biometric_sanity"))
    parser.add_argument("--synthetic-only-confirmed", action="store_true", help="Confirm input images depict only synthetic fictional identities")
    args = parser.parse_args(argv)
    if not args.synthetic_only_confirmed:
        parser.error("Use only known-synthetic portraits and pass --synthetic-only-confirmed; no personal photos")
    try:
        report = run_sanity(args.portraits, args.output)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "Complete" else 2
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Synthetic sanity check unavailable: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
