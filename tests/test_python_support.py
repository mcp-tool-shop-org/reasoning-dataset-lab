"""reasoning-dataset-lab supports current Python: 3.13 and newer, 3.15 the main target."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NL = chr(10)


def test_requires_python_python_version_file_and_lock_agree_on_current_python():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["requires-python"] == ">=3.13"
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.15"
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert lock["requires-python"] == ">=3.13"


def test_role_set_is_pinned_to_a_pypi_release_that_allows_current_python_and_the_lock_agrees():
    from reasoning_dataset_lab.generators import role_set as adapter

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "git+https://" not in pyproject  # PyPI refuses git-URL dependencies
    assert re.findall(r'"role-set==([0-9.]+)"', pyproject) == [adapter.ROLE_SET_RELEASE]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    (locked,) = [p for p in lock["package"] if p["name"] == "role-set"]
    assert locked["version"] == adapter.ROLE_SET_RELEASE
    assert "git" not in locked["source"]
    assert locked["source"].get("registry") == "https://pypi.org/simple"
    import importlib.metadata

    requires_python = importlib.metadata.metadata("role-set")["Requires-Python"]
    assert requires_python == ">=3.13", "role-set must allow the Python this package supports and set no upper bound"


def test_ci_runs_the_suite_on_3_15_with_the_check_name_kept_and_on_3_13_and_3_14():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert NL + "  checks:" + NL in ci
    assert NL + "  test:" + NL in ci
    assert NL + "  codecov:" + NL in ci
    assert NL + "  test-py313:" + NL in ci
    assert NL + "  test-py314:" + NL in ci
    assert 'python-version: "3.12"' not in ci
    checks_job = ci.split(NL + "  checks:" + NL, 1)[1].split(NL + "  test:" + NL, 1)[0]
    assert "- name: Atlas check" in checks_job
    assert "- name: Audit the site's npm tree" in checks_job
    assert "- name: Build site" in checks_job
    test_job = ci.split(NL + "  test:" + NL, 1)[1].split(NL + "  codecov:", 1)[0]
    test_job_code = NL.join(line for line in test_job.splitlines() if not line.lstrip().startswith("#"))
    assert 'python-version: "3.15"' in test_job_code
    assert "--cov-fail-under=90" in test_job_code
    assert "id-token: write" not in test_job_code
    assert "codecov" not in test_job_code.lower()
    codecov_job = ci.split(NL + "  codecov:" + NL, 1)[1].split(NL + "  test-py313:", 1)[0]
    assert "needs: test" in codecov_job
    assert "id-token: write" in codecov_job
    assert "codecov/codecov-action@" in codecov_job
    for leg, version in (("test-py313", "3.13"), ("test-py314", "3.14")):
        body = ci.split(NL + "  " + leg + ":" + NL, 1)[1].split(NL + "  test-py3", 1)[0]
        body_code = NL.join(line for line in body.splitlines() if not line.lstrip().startswith("#"))
        assert f'python-version: "{version}"' in body_code
        assert "- name: Atlas check" not in body_code
        assert "id-token: write" not in body_code
        assert "codecov" not in body_code.lower() and "--no-cov" in body_code  # coverage and the upload run on the 3.15 leg only
    uv_blocks = re.findall(r"uses: astral-sh/setup-uv@[0-9a-f]{40}[^\n]*\n {8}with:\n((?: {10,}[^\n]+\n)+)", ci)
    assert len(uv_blocks) == 4
    for block in uv_blocks:
        assert 'version: "0.13.5"' in block


def test_every_action_in_the_workflows_is_pinned_by_commit_sha_with_a_version_comment():
    found = 0
    for workflow in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        text = workflow.read_text(encoding="utf-8")
        uses = re.findall(r"uses: (\S+)(.*)", text)
        assert uses, workflow.name
        for ref, rest in uses:
            found += 1
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", ref), f"{workflow.name}: {ref} is not pinned by commit sha"
            assert re.search(r"# v\d", rest), f"{workflow.name}: {ref} has no version comment"
    assert found


def test_release_workflow_runs_only_on_version_tags_and_stages_draft_first():
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    on_block = text.split("on:", 1)[1].split("concurrency:", 1)[0]
    assert [line.strip() for line in on_block.strip().splitlines()] == ["push:", "tags:", '- "v*"']
    assert "workflow_dispatch" not in on_block
    assert "actions/attest-build-provenance@" in text
    assert "sigstore/cosign-installer@" in text
    assert "--draft" in text and "--draft=false" in text


def test_the_version_is_the_same_in_pyproject_the_package_and_the_installed_distribution():
    import importlib.metadata

    import reasoning_dataset_lab

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == reasoning_dataset_lab.__version__
    assert importlib.metadata.version("reasoning-dataset-lab") == reasoning_dataset_lab.__version__


def test_the_built_wheel_carries_the_runtime_data_files(tmp_path: Path):
    import shutil
    import subprocess
    import zipfile

    uv = shutil.which("uv")
    assert uv, "uv is required to build the wheel for this check"
    out = tmp_path / "wheel-check"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([uv, "build", "--wheel", "--out-dir", str(out), str(ROOT)], check=True, capture_output=True)
    (wheel,) = list(out.glob("reasoning_dataset_lab-*.whl"))
    names = set(zipfile.ZipFile(wheel).namelist())
    assert "reasoning_dataset_lab/pilot_b/variety_targets.yaml" in names
    for schema in ("item", "part", "provenance", "report"):
        assert f"reasoning_dataset_lab/pilot_b/schemas/{schema}.schema.json" in names


def test_the_installed_role_set_is_the_pinned_release_and_the_citations_name_the_source_commit():
    import importlib.metadata

    import role_set
    from reasoning_dataset_lab.generators import role_set as adapter

    dists = [d for d in importlib.metadata.distributions() if d.metadata["Name"] == "role-set"]
    assert len(dists) == 1, "exactly one role-set distribution must be installed"
    assert dists[0].read_text("direct_url.json") is None, "role-set must come from PyPI, not a git or path install"
    assert importlib.metadata.version("role-set") == adapter.ROLE_SET_RELEASE, "run uv sync --frozen"
    assert role_set.__version__ == adapter.ROLE_SET_RELEASE
    assert adapter.ROLE_SET_FULL_SHA.startswith(adapter.ROLE_SET_COMMIT)
    assert re.fullmatch(r"[0-9a-f]{40}", adapter.ROLE_SET_RELEASE_COMMIT)
    from reasoning_dataset_lab.pilot_b.bakeoff_judge import ONEJEV_COMMIT

    allowed = (adapter.ROLE_SET_COMMIT, adapter.ASPIRE_SI_GATES_COMMIT, ONEJEV_COMMIT[:7])
    # the citations name the source commit the receipts name (role-set 0.3.0's src is identical to it, see the adapter)
    matched_count = 0
    for path in (ROOT / "src" / "reasoning_dataset_lab").rglob("*.py"):
        for cited in re.findall(r"@([0-9a-f]{7})\b", path.read_text(encoding="utf-8")):
            matched_count += 1
            assert cited in allowed, f"{path.name} cites {cited}"
    assert matched_count > 0
