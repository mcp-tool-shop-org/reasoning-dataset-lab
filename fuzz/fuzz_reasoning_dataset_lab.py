"""Atheris fuzzing harness for reasoning-dataset-lab parsers, validators, and guards.

Exercises CPU-only entrypoints:
- Map YAML loading, schema validation, canonical hashing, and canon checks (`reasoning_dataset_lab.map`)
- Five project config loaders and config fingerprinting (`reasoning_dataset_lab.config`)
- Sealed-part JSON-Schema validator (`reasoning_dataset_lab.pilot_b.schema_check`)
- Run-directory `.unverified_judge_done` and `outcome.draft.json` parsers (`reasoning_dataset_lab.pilot_b.run_records`)
- Low-margin/canary dual-key conflict resolution (`reasoning_dataset_lab.pilot_b.low_margin_fields`)
- Sealed bake-off part projection and checksum verification (`reasoning_dataset_lab.pilot_b.bakeoff_project`)
- Loopback Ollama URL guard, verdict readout parser, and num_predict config (`reasoning_dataset_lab.pilot_b.ollama`)
- Value-token normalization (`reasoning_dataset_lab.pilot_b.fact_tables`) and 3-way filename parser (`three_way_wording`)
- CLI argument parser (`reasoning_dataset_lab.cli`)
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import atheris
except ImportError:  # pragma: no cover - native atheris wheel runs on Linux fuzzers
    atheris = None  # type: ignore[assignment]

if atheris is not None:  # pragma: no cover
    with atheris.instrument_imports():
        from reasoning_dataset_lab import cli, config, map as map_mod
        from reasoning_dataset_lab.errors import RdlabError
        from reasoning_dataset_lab.pilot_b import (
            bakeoff_project,
            fact_tables,
            low_margin_fields,
            ollama,
            run_records,
            schema_check,
            three_way_wording,
        )
else:
    from reasoning_dataset_lab import cli, config, map as map_mod
    from reasoning_dataset_lab.errors import RdlabError
    from reasoning_dataset_lab.pilot_b import (
        bakeoff_project,
        fact_tables,
        low_margin_fields,
        ollama,
        run_records,
        schema_check,
        three_way_wording,
    )

_MAX_INPUT_BYTES = 65_536
_SCHEMA_NAMES: tuple[str, ...] = ("item", "part", "provenance", "report")
_CLI_PARSER = cli._build_parser()


def _exercise_text_guards(text: str) -> None:
    line = text.splitlines()[0][:256] if text else ""
    try:
        accepted = ollama.require_loopback_ollama_url(line)
    except RdlabError:
        accepted = None
    if accepted is not None and not accepted.startswith("http://127.0.0.1:"):
        raise RuntimeError(f"require_loopback_ollama_url accepted non-loopback URL: {accepted!r}")

    try:
        ollama.parse_reader_verdict(text[:2048])
    except RdlabError:
        pass

    fact_tables.normalise_value_token(line)
    fact_tables.value_display_form(line)
    three_way_wording.three_way_mode_of_rows_filename(line)


def _exercise_json_and_schemas(text: str) -> None:
    try:
        parsed: Any = json.loads(text)
    except ValueError:
        return

    for schema_name in _SCHEMA_NAMES:
        errs = schema_check.validate(parsed, schema_name)
        if not isinstance(errs, list):
            raise RuntimeError(f"schema_check.validate returned non-list for {schema_name}")

    if isinstance(parsed, dict):
        try:
            low_margin_fields.check_low_margin_canary_conflicts(parsed)
        except low_margin_fields.ConflictingLowMarginCanaryFieldError:
            pass
        try:
            ollama.coerce_num_predict_config(parsed)
        except RdlabError:
            pass


def _exercise_disk_parsers(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)

        # 1. Config files + fingerprint
        proj_dir = base / "proj"
        proj_dir.mkdir()
        for fname in config.FIVE_PROJECT_FILES:
            (proj_dir / fname).write_bytes(data)

        for loader in (
            config.load_project_meta,
            config.load_constitution,
            config.load_terminology,
            config.load_lanes,
            config.load_rubric,
        ):
            try:
                loader(proj_dir)
            except RdlabError:
                pass

        # 2. Map YAML + validation + canonicalization + canon dir
        map_path = proj_dir / "map.yaml"
        map_path.write_bytes(data)
        try:
            map_doc = map_mod.load_map_yaml(map_path)
            map_mod.validate_map(map_doc)
            canonical = map_mod.canonical_map_bytes(map_doc)
            if not canonical.endswith(b"\n"):
                raise RuntimeError("canonical_map_bytes must end with LF")
        except RdlabError:
            pass

        canon_dir = proj_dir / "canon"
        canon_dir.mkdir()
        (canon_dir / "notes.md").write_bytes(data)
        try:
            map_mod.validate_canon_dir(canon_dir)
        except RdlabError:
            pass

        try:
            config.compute_config_fingerprint(proj_dir, map_path=map_path, canon_dir=canon_dir)
        except RdlabError:
            pass

        # 3. Run records (.unverified_judge_done + outcome.draft.json)
        run_dir = base / "run"
        run_dir.mkdir()
        (run_dir / run_records.UNVERIFIED_JUDGE_DONE_FILENAME).write_bytes(data)
        (run_dir / run_records.OUTCOME_DRAFT_FILENAME).write_bytes(data)
        try:
            run_records.read_unverified_passes(run_dir)
        except ValueError:
            pass
        try:
            run_records.read_excluded_incomplete_passes(run_dir)
        except ValueError:
            pass
        try:
            run_records.read_outcome_unverified_passes(run_dir)
        except ValueError:
            pass

        # 4. Sealed part projection (raw checksums/items and checksum-valid malformed items)
        part_dir = base / "part"
        part_dir.mkdir()
        part_bytes = json.dumps({"part_id": "fuzz-part", "items_count": 1}).encode("utf-8")
        (part_dir / "part.json").write_bytes(part_bytes)
        (part_dir / "items.jsonl").write_bytes(data)
        sums = (
            f"{hashlib.sha256(data).hexdigest()}  items.jsonl\n"
            f"{hashlib.sha256(part_bytes).hexdigest()}  part.json\n"
        )
        (part_dir / "checksums.txt").write_text(sums, encoding="utf-8", newline="\n")
        try:
            bakeoff_project.project_part_items(part_dir, base / "proj_out.jsonl")
        except RdlabError:
            pass

        raw_part_dir = base / "raw_part"
        raw_part_dir.mkdir()
        (raw_part_dir / "checksums.txt").write_bytes(data)
        (raw_part_dir / "part.json").write_bytes(data)
        (raw_part_dir / "items.jsonl").write_bytes(data)
        try:
            bakeoff_project.project_part_items(raw_part_dir, base / "raw_proj_out.jsonl")
        except RdlabError:
            pass


def _exercise_cli_parser(text: str) -> None:
    line = text.splitlines()[0][:256] if text else ""
    try:
        tokens = shlex.split(line)[:8]
    except ValueError:
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            _CLI_PARSER.parse_args(tokens)
        except (RdlabError, SystemExit):
            pass


def TestOneInput(data: bytes) -> None:
    """Single-input Atheris fuzz target for reasoning-dataset-lab."""
    if not data or len(data) > _MAX_INPUT_BYTES:
        return

    norm = config.normalize_text_bytes(data)
    if norm.startswith(config.UTF8_BOM) or b"\r" in norm:
        raise RuntimeError("normalize_text_bytes left BOM or CR byte")

    text = data.decode("utf-8", errors="replace")
    _exercise_text_guards(text)
    _exercise_json_and_schemas(text)
    _exercise_disk_parsers(data)
    _exercise_cli_parser(text)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    if atheris is None:
        raise RuntimeError("atheris is required to run the continuous fuzzer (Linux/libFuzzer).")
    atheris.Setup(sys.argv if argv is None else argv, TestOneInput)
    atheris.Fuzz()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
