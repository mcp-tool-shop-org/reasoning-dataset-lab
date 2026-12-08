"""Deterministic cross-platform corpus tests exercising the Atheris fuzz target."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fuzz.fuzz_reasoning_dataset_lab import TestOneInput  # noqa: E402

_CORPUS_SEEDS: tuple[bytes, ...] = (
    b"",
    b"\x00",
    b"\xff\xfe\xfd\x80",
    b"\xef\xbb\xbfhello\r\nworld\r",
    b"http://127.0.0.1:11434\n",
    b"http://127.0.0.1:99999\n",
    b"http://127.0.0.1:notaport\n",
    b"http://[::1\n",
    b"https://example.com:11434\n",
    b"http://user:pass@127.0.0.1:11434\n",
    b"{}",
    b"[]",
    b"null",
    b"12345",
    b'"just a string"',
    b"{1: 2, a: b}",
    b"map_version: 1\ndataset: x\naxes:\n  kind: [B]\n",
    b"map_version: true\ndataset: 123\n",
    b"2026-10-29: bad-date-key\n",
    json.dumps({"rules": ["r1"], "traits": {"T10": {}}, "lanes": [], "plugin": "x"}).encode("utf-8"),
    json.dumps({"lanes": [{"id": "B", "id_patterns": ["*"]}]}).encode("utf-8"),
    json.dumps({"low_margin_item_ids": ["a"], "canary_item_ids": ["b"]}).encode("utf-8"),
    json.dumps({"unverified_passes": ["mu-judge:binary"], "judges_completed": []}).encode("utf-8"),
    json.dumps({"id": "item-1", "material": "1. A.", "claim": "B."}).encode("utf-8"),
    b"mu-judge\tbinary\tmu-judge.json\n",
    b"mu-judge:three_way\n../escape.json\n",
    b"map check examples/t10-pilot-a.map.yaml\n",
    b"--version\n",
    b"--unknown-flag\n",
    (ROOT / "examples" / "t10-pilot-a.map.yaml").read_bytes(),
    b"A" * 70_000,
)


def test_fuzz_corpus_seeds() -> None:
    for seed in _CORPUS_SEEDS:
        TestOneInput(seed)


def test_fuzz_corpus_deterministic_random_bytes() -> None:
    rng = random.Random(20261208)
    for i in range(250):
        size = i % 512
        payload = rng.randbytes(size)
        TestOneInput(payload)


def test_fuzz_regression_guards(tmp_path: Path) -> None:
    import pytest

    from reasoning_dataset_lab import config, map as map_mod
    from reasoning_dataset_lab.errors import RdlabError
    from reasoning_dataset_lab.pilot_b import bakeoff_project, ollama

    # 1. Invalid UTF-8 in project config & map.yaml raises RdlabError, not UnicodeDecodeError
    bad_json = tmp_path / "project.json"
    bad_json.write_bytes(b"\xff\xfe\x80")
    with pytest.raises(RdlabError, match="CONFIG_READ_ERROR"):
        config.load_project_meta(tmp_path)

    bad_map = tmp_path / "map.yaml"
    bad_map.write_bytes(b"\xff\xfe\x80")
    with pytest.raises(RdlabError, match="MAP_READ_ERROR"):
        map_mod.load_map_yaml(bad_map)

    # 2. Non-string keys in YAML mapping raise RdlabError, not TypeError
    with pytest.raises(RdlabError, match="MAP_INVALID_KEY"):
        map_mod.validate_map({1: "x", "map_version": 1})

    # 3. Invalid port / IPv6 URL raises RdlabError, not ValueError
    for bad_url in ("http://127.0.0.1:99999", "http://127.0.0.1:abc", "http://[::1"):
        with pytest.raises(RdlabError, match="PILOT_B_NON_LOOPBACK_URL"):
            ollama.require_loopback_ollama_url(bad_url)

    # 4. Invalid UTF-8 in checksums.txt or checksum-valid items.jsonl raises RdlabError
    part_dir = tmp_path / "part"
    part_dir.mkdir()
    (part_dir / "checksums.txt").write_bytes(b"\xff\xfe")
    with pytest.raises(RdlabError, match="PROJECTION_PART_INVALID"):
        bakeoff_project.project_part_items(part_dir, tmp_path / "out.jsonl")

    part_dir2 = tmp_path / "part2"
    part_dir2.mkdir()
    pbytes = json.dumps({"part_id": "p2", "items_count": 1}).encode("utf-8")
    ibytes = b"\xff\xfe\x80"
    (part_dir2 / "part.json").write_bytes(pbytes)
    (part_dir2 / "items.jsonl").write_bytes(ibytes)
    import hashlib

    (part_dir2 / "checksums.txt").write_text(
        f"{hashlib.sha256(ibytes).hexdigest()}  items.jsonl\n"
        f"{hashlib.sha256(pbytes).hexdigest()}  part.json\n",
        encoding="utf-8",
    )
    with pytest.raises(RdlabError, match="PROJECTION_PART_INVALID"):
        bakeoff_project.project_part_items(part_dir2, tmp_path / "out2.jsonl")
