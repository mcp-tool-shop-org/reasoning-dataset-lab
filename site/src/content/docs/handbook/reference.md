---
title: Reference
description: The rdlab commands and their exit codes.
sidebar:
  order: 5
---

## Commands

| Command | What it does | Needs a model |
|---|---|---|
| `rdlab map check <map.yaml>` | Validates a dataset map and prints its canonical SHA-256. | No |
| `rdlab project fingerprint <dir> --map <map.yaml>` | Hashes the five project files, the map and `canon/`. | No |
| `rdlab models` | Lists the models a Pilot B build pins. | No |
| `rdlab models --verify-live --licence-registry <path>` | Checks the live Ollama manifests and licence digests against a licence registry. | Ollama on loopback |
| `rdlab variety` | Computes the deterministic variety report for a Pilot B build. | No |
| `rdlab pilot-b --stub N` | A calibration run of N triads on the real models; seals nothing. | Yes |
| `rdlab pilot-b calibrate` | Measures total `eval_count` for one operation; writes `calibration.json`. | Yes |
| `rdlab pilot-b` | Builds the Pilot B critic test set. | Yes |
| `rdlab pilot-b certify-values` | Certifies the generator's value sets with two blind readers. | Yes |
| `rdlab pilot-b verify-values-manifest <manifest>` | Checks that a certification manifest certifies every current value set and that its hashes still match. | No |
| `rdlab pilot-b compare-arms` | Compares two certification runs. | No |
| `rdlab bakeoff-part --output-dir <dir>` | Builds the writer-only Kind-D (T10) judge bake-off part from v3-certified value sets (`--mock-writer` or `--construction anchored-two-hop` need no model). | Yes (default `writer`) |
| `rdlab bakeoff-probe --part-dir <dir> --keys <keys.sealed.jsonl> --out <report.json>` | Runs the out-of-fold shortcut probe and role/closure class-share gates on a judge bake-off part. | No |
| `rdlab bakeoff-lockcheck-anchors --part-dir <dir> --out <file>` | Writes a lock-check window's 50 label-blind LC-1 anchors (`rdlab-lc1-anchors-v1`) as an upload projection with a manifest. | No |
| `rdlab bakeoff-project --part-dir <dir> --out <file>` | Writes the `{id, material, claim}` upload projection of a sealed part and its SHA-256 outside the part. | No |
| `rdlab bakeoff-judge --output-dir <dir>` | Runs one judge over `part_bakeoff_sealed/items.jsonl` without opening `sealed_store/`, or hashes outputs into `outputs-closed.json` with `--outputs-closed`. | Yes (unless `--fake-transport` or `--outputs-closed`) |
| `rdlab bakeoff-judge-score --judge-dir <dir> --keys <keys.sealed.jsonl> --out <summary.json> --sealed-out <stem>` | Verifies `outputs-closed.json`, joins judge rows with `keys.sealed.jsonl`, and writes sealed per-row outputs and public aggregates. | No |
| `rdlab bakeoff-canary-tolerance --part-dir <dir> --out <json>` | Runs the 10-item canary set repeatedly on fake/CPU transport and writes the empirical maximum log-prob deviation. | No |
| `rdlab bakeoff-logprob-mass --judge-dir <dir> --part-dir <dir>` | Verifies that summed `yes`+`no` variant probability mass meets `--threshold` (default `0.99`) for binary calls on the burned pilot part. | No |
| `rdlab --version` | Prints the version. | No |

Run `rdlab <command> --help` for every flag.

## Exit codes

- `0`: success.
- `1`: refused. A structured `{code, message, hint}` JSON error goes to stderr.
- `2`: a usage or file error, in the same structured form.

## Licence registry

`rdlab pilot-b`, `rdlab pilot-b calibrate` and `rdlab models --verify-live` require `--licence-registry <path>` pointing at
a `licences/registry.json` file. Omitting it refuses the run with `PILOT_B_LICENCE_REGISTRY_REQUIRED`. The build report
records the registry path, its SHA-256 and the read date of each licence entry the model chain used.

## What a build records

`pilot_b_report.json` and `provenance.jsonl` record the registry, each adapter's class, `num_ctx` and `max_num_ctx`, the
`num_predict` values and where each came from, and for every call the model, its digest, the prompt's SHA-256, the token
count, `thinking_words`, and the wall time.
