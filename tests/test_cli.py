"""Tests for the `rdlab` CLI entry point (`map check` and `project fingerprint`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reasoning_dataset_lab.cli import main, run_cli
from reasoning_dataset_lab.errors import EXIT_CLEAN, EXIT_REFUSED, EXIT_USAGE

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_MAP_PATH = REPO_ROOT / "examples" / "t10-pilot-a.map.yaml"


def test_cli_map_check_passes_on_example(capsys: pytest.CaptureFixture[str]) -> None:
    code = run_cli(["map", "check", str(EXAMPLE_MAP_PATH)])
    assert code == EXIT_CLEAN
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["status"] == "ok"
    assert payload["dataset"] == "verifier-t10-pilot-a"
    assert payload["cells_total"] == 24
    assert payload["cells_buildable"] == 24
    assert payload["cells_zero_capacity"] == 0
    assert payload["target_total"] == 60


def test_cli_map_check_refuses_target_exceeding_capacity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_map = tmp_path / "bad-target.map.yaml"
    raw = EXAMPLE_MAP_PATH.read_text(encoding="utf-8")
    # Change the first buildable cell's target from 3 to 6 while capacity is 5
    assert "target: 3, capacity: 5" in raw
    bad_map.write_text(raw.replace("target: 3, capacity: 5", "target: 6, capacity: 5", 1), encoding="utf-8")

    code = run_cli(["map", "check", str(bad_map)])
    assert code == EXIT_REFUSED
    captured = capsys.readouterr()
    assert captured.out == ""
    err_obj = json.loads(captured.err)
    assert set(err_obj.keys()) == {"code", "message", "hint"}
    assert err_obj["code"] == "MAP_TARGET_EXCEEDS_CAPACITY"
    assert "target 6 > capacity 5" in err_obj["message"]


def test_cli_project_fingerprint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(["project", "fingerprint", str(tmp_path), "--map", str(EXAMPLE_MAP_PATH)])
    assert code == EXIT_CLEAN
    captured = capsys.readouterr()
    fp = captured.out.strip()
    assert len(fp) == 64
    assert all(c in "0123456789abcdef" for c in fp)


def test_cli_usage_errors(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (
        [],
        ["map"],
        ["project"],
        ["unknown-cmd"],
        ["map", "check", "nonexistent-file.map.yaml"],
    ):
        code = run_cli(argv)
        assert code == EXIT_USAGE
        captured = capsys.readouterr()
        err_obj = json.loads(captured.err)
        assert set(err_obj.keys()) == {"code", "message", "hint"}


def test_cli_main_raises_system_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["rdlab", "map", "check", str(EXAMPLE_MAP_PATH)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == EXIT_CLEAN


def test_cli_refuses_binary_non_utf8_and_bad_extension_in_canon(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    map_copy = tmp_path / "map.yaml"
    map_copy.write_text(EXAMPLE_MAP_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    canon_dir = tmp_path / "canon" / "trait"
    canon_dir.mkdir(parents=True)

    # 1. NUL byte in .yaml canon file -> refused with exit code 1 by both map check and project fingerprint
    canon_file = canon_dir / "t10.yaml"
    canon_file.write_bytes(b"id: trait:T10\x00binary")

    assert run_cli(["map", "check", str(map_copy)]) == EXIT_REFUSED
    err_map = json.loads(capsys.readouterr().err)
    assert err_map["code"] == "CANON_BINARY_FILE"

    assert run_cli(["project", "fingerprint", str(tmp_path)]) == EXIT_REFUSED
    err_fp = json.loads(capsys.readouterr().err)
    assert err_fp["code"] == "CANON_BINARY_FILE"

    # 2. Invalid UTF-8 bytes in .yaml canon file -> refused with exit code 1 (no UnicodeDecodeError escape)
    canon_file.write_bytes(b"\xff\xfe\xfd")
    assert run_cli(["map", "check", str(map_copy)]) == EXIT_REFUSED
    err_utf8_map = json.loads(capsys.readouterr().err)
    assert err_utf8_map["code"] == "CANON_INVALID_UTF8"

    assert run_cli(["project", "fingerprint", str(tmp_path)]) == EXIT_REFUSED
    err_utf8_fp = json.loads(capsys.readouterr().err)
    assert err_utf8_fp["code"] == "CANON_INVALID_UTF8"

    # 3. Disallowed extension (.bin) in canon/ -> refused with exit code 1
    canon_file.unlink()
    bad_ext = canon_dir / "t10.bin"
    bad_ext.write_text("plain text but wrong extension\n", encoding="utf-8")
    assert run_cli(["map", "check", str(map_copy)]) == EXIT_REFUSED
    err_ext_map = json.loads(capsys.readouterr().err)
    assert err_ext_map["code"] == "CANON_INVALID_EXTENSION"

    assert run_cli(["project", "fingerprint", str(tmp_path)]) == EXIT_REFUSED
    err_ext_fp = json.loads(capsys.readouterr().err)
    assert err_ext_fp["code"] == "CANON_INVALID_EXTENSION"

    # 4. Valid UTF-8 text canon files (.yaml, .yml, .json, .txt, .md) pass both commands
    bad_ext.unlink()
    (canon_dir / "t10.yaml").write_text("id: trait:T10\n", encoding="utf-8")
    (canon_dir / "notes.md").write_text("# Notes\n", encoding="utf-8")
    assert run_cli(["map", "check", str(map_copy)]) == EXIT_CLEAN
    capsys.readouterr()
    assert run_cli(["project", "fingerprint", str(tmp_path)]) == EXIT_CLEAN
    capsys.readouterr()


def test_cli_structured_stderr_on_refusals_and_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import reasoning_dataset_lab.cli as cli_mod
    from reasoning_dataset_lab.pilot_b import value_certification as vc

    # 1. rdlab pilot-b verify-values-manifest emits structured {code, message, hint} JSON on stderr on refusal
    empty_manifest = tmp_path / "empty_manifest.json"
    doc = {
        "format": vc.CERT_FORMAT,
        "date": "2026-10-26",
        "readers": [],
        "sets": [],
    }
    doc["content_sha256"] = vc.content_hash(doc)
    vc.write_manifest(empty_manifest, doc)
    rc_vm = run_cli(["pilot-b", "verify-values-manifest", str(empty_manifest)])
    assert rc_vm == EXIT_REFUSED
    cap_vm = capsys.readouterr()
    out_vm = json.loads(cap_vm.out)
    assert out_vm["problems"] > 0
    err_vm = json.loads(cap_vm.err)
    assert set(err_vm.keys()) == {"code", "message", "hint"}
    assert err_vm["code"] == "PILOT_B_VALUES_MANIFEST_INVALID"

    # 2. rdlab variety emits structured {code, message, hint} JSON on stderr when gate fails
    monkeypatch.setattr(
        cli_mod,
        "evaluate_build_variety",
        lambda *_a, **_kw: {"gate_status": "fail", "leak": ["role_leak"]},
    )
    rc_var = run_cli(["variety", str(tmp_path), "--json"])
    assert rc_var == EXIT_REFUSED
    cap_var = capsys.readouterr()
    assert json.loads(cap_var.out)["gate_status"] == "fail"
    err_var = json.loads(cap_var.err)
    assert set(err_var.keys()) == {"code", "message", "hint"}
    assert err_var["code"] == "PILOT_B_VARIETY_GATE_FAILED"

    # 3. rdlab bakeoff-probe emits structured {code, message, hint} JSON on stderr when probe fails
    monkeypatch.setattr(
        cli_mod,
        "evaluate_bakeoff_probe_files",
        lambda **_kw: {"passed": False, "gate_1_oof_passed": False, "gate_2_shares_passed": True},
    )
    rc_probe = run_cli(
        [
            "bakeoff-probe",
            "--part-dir",
            str(tmp_path),
            "--keys",
            str(tmp_path / "k.jsonl"),
            "--out",
            str(tmp_path / "out.json"),
        ]
    )
    assert rc_probe == EXIT_REFUSED
    cap_probe = capsys.readouterr()
    assert json.loads(cap_probe.out)["passed"] is False
    err_probe = json.loads(cap_probe.err)
    assert set(err_probe.keys()) == {"code", "message", "hint"}
    assert err_probe["code"] == "BAKEOFF_PROBE_GATE_FAILED"

    # 4. Unhandled OSError inside CLI command returns structured EXIT_USAGE (2) JSON on stderr (no traceback)
    def _raise_os_error(*_a: object, **_kw: object) -> object:
        raise PermissionError("simulated permission denied")

    monkeypatch.setattr(cli_mod, "check_map_file", _raise_os_error)
    rc_os = run_cli(["map", "check", str(EXAMPLE_MAP_PATH)])
    assert rc_os == EXIT_USAGE
    cap_os = capsys.readouterr()
    assert cap_os.out == ""
    err_os = json.loads(cap_os.err)
    assert set(err_os.keys()) == {"code", "message", "hint"}
    assert err_os["code"] == "CLI_IO_ERROR"
    assert "simulated permission denied" in err_os["message"]


def test_cli_help_discoverability_judges_subcommands_variety_and_shortcut_citation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from reasoning_dataset_lab.cli import _build_parser
    from reasoning_dataset_lab.errors import RdlabError
    from reasoning_dataset_lab.generators.role_set import validate_shortcut_join
    from reasoning_dataset_lab.map import WRONG_FAMILY_REGISTRY_SOURCE
    from reasoning_dataset_lab.pilot_b.bakeoff_judge import JUDGE_SPECS

    parser = _build_parser()

    # 1. rdlab pilot-b --help lists all 4 subcommands while preserving direct pilot-b flag parsing
    with pytest.raises(SystemExit) as exc_pb_help:
        run_cli(["pilot-b", "--help"])
    assert exc_pb_help.value.code == 0
    pb_help = capsys.readouterr().out
    for subcmd in ("calibrate", "certify-values", "verify-values-manifest", "compare-arms"):
        assert subcmd in pb_help
        with pytest.raises(SystemExit) as exc_sub_help:
            run_cli(["pilot-b", subcmd, "--help"])
        assert exc_sub_help.value.code == 0
        assert f"rdlab pilot-b {subcmd}" in capsys.readouterr().out

    parsed_direct = parser.parse_args(["pilot-b", "--stub", "4", "--output-dir", str(tmp_path)])
    assert parsed_direct.command == "pilot-b"
    assert parsed_direct.stub_count == 4
    assert parsed_direct.pilot_b_command is None

    # 2. rdlab bakeoff-judge --help lists every judge in sorted(JUDGE_SPECS), including all 5 D5c judges
    with pytest.raises(SystemExit) as exc_bj_help:
        run_cli(["bakeoff-judge", "--help"])
    assert exc_bj_help.value.code == 0
    bj_help = capsys.readouterr().out
    for judge_id in sorted(JUDGE_SPECS):
        assert judge_id in bj_help

    # 3. rdlab variety --help has no stale DESIGN.md §11c reference
    with pytest.raises(SystemExit) as exc_var_help:
        run_cli(["variety", "--help"])
    assert exc_var_help.value.code == 0
    var_help = capsys.readouterr().out + parser.format_help()
    assert "DESIGN.md" not in var_help
    assert "11c" not in var_help

    # 4. bakeoff-logprob-mass requires --part-dir (EXIT_USAGE == 2 when missing)
    rc_missing_part = run_cli(["bakeoff-logprob-mass", "--judge-dir", str(tmp_path)])
    assert rc_missing_part == EXIT_USAGE
    err_missing = json.loads(capsys.readouterr().err)
    assert err_missing["code"] == "CLI_USAGE_ERROR"
    assert "--part-dir" in err_missing["message"]

    # 5. Shortcut registry line citation is shortcuts.py:21-43@d29499f in both map.py and generators/role_set.py
    assert WRONG_FAMILY_REGISTRY_SOURCE == "src/role_set/generate/shortcuts.py:21-43@d29499f (REGISTRY)"
    with pytest.raises(RdlabError) as exc_join:
        validate_shortcut_join("T10", "nonexistent_shortcut_family")
    assert "src/role_set/generate/shortcuts.py:21-43@d29499f" in exc_join.value.message
