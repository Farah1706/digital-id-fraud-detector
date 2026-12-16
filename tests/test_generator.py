import hashlib
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image
import imagehash

from simulator.traffic_generator import generate_traffic


def test_generator_is_reproducible_balanced_and_interleaved(tmp_path):
    first = generate_traffic(output_dir=tmp_path)
    hashes = [hashlib.sha256(Path(r["document_path"]).read_bytes()).hexdigest() for r in first if r["document_path"]]
    second = generate_traffic(output_dir=tmp_path)
    assert first == second
    assert hashes == [hashlib.sha256(Path(r["document_path"]).read_bytes()).hexdigest() for r in second if r["document_path"]]
    assert Counter(r["attack_type"] for r in first) == {"legitimate": 160, "stuffing": 25, "synthetic": 25, "forged": 25}
    for attack in ("stuffing", "synthetic", "forged"):
        assert Counter(r["attack_variant"] for r in first if r["attack_type"] == attack) == {"EASY": 15, "HARD": 10}
    timestamps = [r["timestamp"] for r in first]
    assert timestamps == sorted(timestamps)
    assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", stamp) for stamp in timestamps)
    assert first[0]["attack_type"] == "legitimate"
    assert len({r["attack_type"] for r in first[:35]}) >= 3
    assert all(r["face_required"] is True for r in first)
    assert all(r["document_path"] for r in first)


def test_stuffing_has_stable_device_and_rotating_hard_ips(tmp_path):
    events = generate_traffic(output_dir=tmp_path)
    easy = [r for r in events if r["attack_type"] == "stuffing" and r["attack_variant"] == "EASY"]
    assert len({r["device_id"] for r in easy}) == 1
    assert len({r["ip_address"] for r in easy}) == 1
    span = (datetime.fromisoformat(easy[-1]["timestamp"]) - datetime.fromisoformat(easy[0]["timestamp"])).total_seconds()
    assert 20 <= len(easy) / span * 60 <= 35
    hard = [r for r in events if r["attack_type"] == "stuffing" and r["attack_variant"] == "HARD"]
    assert len({r["device_id"] for r in hard}) == 1
    assert len({r["ip_address"] for r in hard}) >= 2
    for ip in {r["ip_address"] for r in hard}:
        ip_rows = [r for r in hard if r["ip_address"] == ip]
        deltas = [(datetime.fromisoformat(b["timestamp"]) - datetime.fromisoformat(a["timestamp"])).total_seconds() for a, b in zip(ip_rows, ip_rows[1:])]
        assert all(2 <= 60 / delta <= 4 for delta in deltas)


def test_reuse_labels_and_unique_document_backgrounds(tmp_path):
    events = generate_traffic(output_dir=tmp_path)
    legit = [r for r in events if r["attack_type"] == "legitimate"]
    reference_hashes = {hashlib.sha256(Path(r["document_path"]).read_bytes()).hexdigest() for r in legit}
    reuse = [r for r in events if r["attack_type"] == "synthetic" and r["attack_variant"] == "HARD"]
    assert sum(hashlib.sha256(Path(r["document_path"]).read_bytes()).hexdigest() in reference_hashes for r in reuse) == 5
    forged = [r for r in events if r["attack_type"] == "forged"]
    assert all(hashlib.sha256(Path(r["document_path"]).read_bytes()).hexdigest() not in reference_hashes for r in forged)
    phashes = []
    for row in legit:
        with Image.open(row["document_path"]) as im:
            phashes.append(imagehash.phash(im))
    assert min(a - b for i, a in enumerate(phashes) for b in phashes[i + 1:]) > 6
    final = generate_traffic("final-test", output_dir=tmp_path)
    assert not {r["document_path"] for r in events if r["document_path"]} & {r["document_path"] for r in final if r["document_path"]}
