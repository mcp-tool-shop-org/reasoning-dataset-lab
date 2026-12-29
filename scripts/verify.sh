#!/usr/bin/env bash
# One command: ruff lint, tests with the coverage floor, example map, Atlas check, site npm audit gate, build, and smoke install.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --frozen
uv run ruff check src tests scripts fuzz
uv run pytest -W error -q
uv run rdlab map check examples/t10-pilot-a.map.yaml
npx --yes @dogfood-lab/atlas@1.28.0 check
(
  cd site
  npm ci
  audit_report="$(mktemp)"
  trap 'rm -f "$audit_report"' EXIT
  set +e
  npm audit --audit-level=high --json > "$audit_report"
  audit_exit=$?
  set -e
  node ../scripts/check-audit-allowlist.mjs "$audit_report" ../.github/audit-allowlist.json "$audit_exit" package-lock.json
)
rm -rf dist
uv build
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
uv venv -q "$tmp/venv"
uv pip install -q --python "$tmp/venv/bin/python" dist/*.whl 2>/dev/null || uv pip install -q --python "$tmp/venv/Scripts/python.exe" dist/*.whl
"$tmp/venv/bin/rdlab" --version 2>/dev/null || "$tmp/venv/Scripts/rdlab.exe" --version
echo "verify: OK"
