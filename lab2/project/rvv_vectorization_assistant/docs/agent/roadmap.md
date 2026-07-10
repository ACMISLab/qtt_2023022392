# Roadmap (Detailed)

This file holds the **longer-term plan** so `AGENTS.md` can stay small.

## Near-term

- Add a focused research/design note for semantic repair + performance tuning and use it to prioritize implementation work: `docs/agent/semantic_repair_and_perf_research.md`.
- Validation diagnostics in artifacts: always persist compile/run commands and full stdout/stderr when useful.
- Fill gaps when a stage fails early (e.g. harness generation): persist exception + minimal repro inputs into the run artifacts.
- Make `report.md` link directly to key artifact files (not only directories).
- Implement Suite-Based Validation V2 (function-only CLI) backed by stable suite runners and `--wrap` symbol redirection (TSVC_2 + pgvector_basic).
- Delete V1 validation codepaths (dynamic harness/test generation, `--source`/`--test-harness` CLI) after V2 is end-to-end.

## Medium-term

- Improve performance testing stability (repeat counts, warmups, noise control) and record the exact methodology per run.
- Expand batch runs from “single function smoke tests” to full suites (pgvector-60, TSVC sets) with clear per-function pass/fail reasons.
