# Compile-Failure Convergence (RVV Intrinsics Allowlist + Fix Loop)

## Problem
In suite-scale runs (TSVC_2/nonvec 53 kernels + pgvector 60 functions), the dominant failure mode can be **compile_failed** caused by:

- LLM inventing `__riscv_*` names that do not exist in the target toolchain's `riscv_vector.h`
- wrong intrinsic signature (especially missing `vl` on `vfadd/vfsub/vfmul/...`)
- wrong type suffix (`f32m1` vs `i32m1`, etc.)
- reduction patterns that do not match the toolchain intrinsics

This wastes remote compile cycles and makes iteration ineffective because the model repeats the same "syntax-level" errors.

## Goals
- Base enforcement on the **actual remote toolchain**: extract an allowlist from the remote `riscv_vector.h`.
- Fail fast before remote compile when the output uses:
  - unknown intrinsic names (not in allowlist)
  - obvious signature mismatch (arg count mismatch vs DB prototype, typically missing `vl`)
- Add a dedicated compile-fix loop that:
  - injects **allowed intrinsic signatures** on-demand
  - suggests closest allowed replacements for unknown intrinsics
  - rewrites the function to become compilable, then re-runs validation immediately

## Key Pieces

### 1) Remote Toolchain Allowlist
Extract per-run allowlist by SSH.

Important caveat:
- On some GCC toolchains, `/usr/lib/gcc/.../include/riscv_vector.h` is a small wrapper that uses `#pragma riscv intrinsic "vector"`.
  In that mode, intrinsic declarations are injected by the compiler and are not textually present in the header, so a grep-based
  "full allowlist" cannot be recovered from the header alone.

- locate `riscv_vector.h` via `$CC -print-file-name=include` (fallback to `$CC -print-resource-dir` for clang)
- `grep` all `__riscv_*` tokens and `sort -u`
- record metadata: compiler, version, header path, sha256 (best-effort), symbols list

Artifacts:
- `results/run_artifacts/<run_id>/toolchain/iter_00/toolchain/riscv_vector_allowlist.json`

### 2) Preflight (Fail-Fast)
Before calling remote compilation/validation:

- extract used `__riscv_*` tokens from optimized code
- if allowlist exists:
  - `unknown = used - allowlist`
  - if `unknown` non-empty: mark as `compile_failed` and route to compile-fix stage
- optional signature sanity check:
  - for intrinsics present in the DB, compare call-site arg count vs prototype param count
  - mismatches route to compile-fix stage (common case: missing `vl`)

When the toolchain allowlist is not effective (e.g. GCC pragma header), preflight falls back to DB presence checks to catch
invented intrinsic names, and uses signature checks (arg count vs prototype) to catch missing `vl`.

### 3) Compile-Fix Stage
New pipeline stage: `compile_error_analysis`

- input:
  - `compile_output` (either preflight-generated or remote compiler stderr)
  - failed function code
  - semantic contract (best-effort)
  - **allowed intrinsic signatures** (on-demand injection)
  - closest allowed replacement candidates (with signatures)
- output:
  - fixed `{{ function_name }}` code only

Flow:
- `VALIDATION (compile_failed)` -> `COMPILE_ERROR_ANALYSIS` -> `VALIDATION`
- bounded attempts per optimization iteration (`max_compile_fix_attempts`, default 2)
- if exceeded: fall back to the normal lesson/optimization iteration loop

## Prompting
Templates:
- `prompts/templates/optimization/vectorization_optimization.toml`:
  - optional block `rvv_intrinsics_allowlist` that injects **signature lines** (prototypes), not just names
- `prompts/templates/optimization/compile_error_analysis.toml`:
  - dedicated prompt for compile failures (unknown intrinsic, missing `vl`, etc.)

Injection strategy:
- initial optimization prompt: inject a minimal, high-utility signature set filtered by inferred data type
- compile-fix prompt: inject signatures for only the referenced intrinsics + suggestions for unknowns

## Acceptance
- compile_failed count should drop materially in TSVC53/pgvector60 suites under `--max-iterations 5 --target-speedup 1.0`
- failures should shift toward true semantic/performance issues rather than invented intrinsics or missing `vl`
