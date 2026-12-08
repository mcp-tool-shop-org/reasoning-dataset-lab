# Contributing to reasoning-dataset-lab

Thank you for contributing to **reasoning-dataset-lab** (`mcp-tool-shop-org/reasoning-dataset-lab`).

## Development Setup

`reasoning-dataset-lab` supports Python 3.13+ (with 3.15 as the primary target) and uses
[uv](https://docs.astral.sh/uv/) with a committed `uv.lock`:

```bash
git clone https://github.com/mcp-tool-shop-org/reasoning-dataset-lab.git
cd reasoning-dataset-lab
uv sync --frozen
```

For the Astro/Starlight landing and handbook site under `site/` (Node.js 22+):

```bash
cd site
npm ci
npm run build
```

## Running Tests

Run the CPU-only test suite with warnings treated as errors:

```bash
uv run pytest -W error -n auto --dist worksteal
```

Line and branch coverage has a 90% floor configured in `pyproject.toml`.
`scripts/verify.sh` runs install, tests, `rdlab map check examples/t10-pilot-a.map.yaml`,
wheel/sdist build, and a clean-venv CLI smoke check.

## Linting, Dependency Audits, and Repository Map

Run Ruff and dependency audits before opening a pull request:

```bash
ruff check src tests scripts fuzz
uv tool run pip-audit -s osv --skip-editable
cd site && npm audit --audit-level=high
```

Whenever tracked directories or top-level files are added, renamed, or removed,
update and verify the committed Atlas repository map:

```bash
npx --yes @dogfood-lab/atlas@1.28.0 map
npx --yes @dogfood-lab/atlas@1.28.0 check
```

## Fuzzing

An Atheris fuzz harness lives at `fuzz/fuzz_reasoning_dataset_lab.py`, exercising map YAML
loading and validation (`reasoning_dataset_lab.map`), project config loaders and
fingerprinting (`reasoning_dataset_lab.config`), sealed-part JSON-Schema validation
(`reasoning_dataset_lab.pilot_b.schema_check`), run-directory marker/outcome parsing
(`reasoning_dataset_lab.pilot_b.run_records`), low-margin/canary dual-key conflict checks
(`reasoning_dataset_lab.pilot_b.low_margin_fields`), sealed-part projection
(`reasoning_dataset_lab.pilot_b.bakeoff_project`), loopback Ollama URL and verdict guards
(`reasoning_dataset_lab.pilot_b.ollama`), value normalization (`fact_tables`), 3-way row
filename parsing (`three_way_wording`), and CLI argument parsing (`cli`).

A deterministic seed, malformed-input, and random-byte corpus runs under `pytest`
on every platform without requiring a native `libFuzzer` wheel:

```bash
uv run pytest tests/test_fuzz_corpus.py --no-cov -W error
```

On Linux with `atheris` installed, run continuous coverage-guided fuzzing directly:

```bash
python fuzz/fuzz_reasoning_dataset_lab.py -max_total_time=60
```

## Pull Request Workflow

1. Create a focused branch from `main`.
2. Add or update tests alongside any parser, validator, generator, or CLI change.
3. Keep every GitHub Actions workflow step pinned to a 40-character commit SHA
   with a `# vX.Y.Z` version comment (enforced by `tests/test_python_support.py`).
4. Ensure `ruff check src tests scripts fuzz`, `pytest -W error`,
   `rdlab map check examples/t10-pilot-a.map.yaml`, and
   `npx --yes @dogfood-lab/atlas@1.28.0 check` all exit `0`.
5. Open a pull request against `main` with a clear summary of what changed and why.

For security vulnerabilities, do **not** open a public issue; follow the private
disclosure instructions in [SECURITY.md](SECURITY.md).
