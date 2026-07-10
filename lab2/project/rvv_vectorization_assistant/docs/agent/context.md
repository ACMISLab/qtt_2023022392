# Agent Context (Canonical)

This document is the **stable, up-to-date context** for working on this repository. Keep it short; move deep dives to other docs and link them from here.

## What this project does

An RVV (RISC‑V Vector) vectorization / optimization assistant for C kernels (notably **pgvector basic compute functions** and **TSVC kernels**).

Typical loop:
1) analyze (AST / vectorization / assembly),
2) propose optimized code (knowledge base + LLM),
3) validate **semantic correctness** (checksum) and **performance** (timing/speedup),
4) iterate until target met (or max iterations).

## Canonical entrypoints

- `main.py`: the only CLI entrypoint (supports `--config` mode and `--source + --function` mode).
- `orchestration/vectorization_orchestrator.py`: pipeline stage routing and iteration control.
- `orchestration/vectorization_executor.py`: stage execution (analysis/optimization/validation + iterative analysis stages).

## Where results live

- Runtime logs (plain text): `logs/session_<timestamp>_<pid>.log`
- Human artifacts (per run): `results/run_artifacts/<run_id>/`
  - `report.md`: top-level summary
  - `<function>/iter_XX/<stage>/...`: per-stage artifacts when running the full pipeline

See `docs/agent/runbook.md` for “how to run” and “how to find the latest report”.

## Remote execution

Remote compile/run is **config-driven** in `config/config.yaml` under `remote_execution`.
When enabled, validation uses `remote/ssh_executor.py` via `validation/execution_engine.py`.

## Deeper references (may be partially historical)

- Module design docs: `docs/modules/README.md`
- Requirements / background: `docs/requirements.md`

## Design notes

- Function-name-only runs + suite-based validation: `docs/agent/function_name_only_validation_design.md`
- Iterative optimization design: `docs/agent/iterative_optimization_design.md`
