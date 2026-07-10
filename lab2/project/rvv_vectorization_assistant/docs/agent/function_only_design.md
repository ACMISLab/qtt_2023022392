# Function-Only Validation + Optimization Design (TSVC + pgvector)

This document describes the **new target architecture** for "function-name only" execution. It is written as a clean design and is **not** constrained by the current implementation. The current implementation can be deleted once this design is implemented end-to-end.

## Goals

- User runs by **function name only** (no `source_file`, no per-function `test_harness` input).
- Validation uses **existing upstream runtimes**:
  - TSVC kernels validated through `TSVC_2` runtime init/checksum.
  - pgvector basic compute validated through a stable, shared harness (not per-function ad-hoc files).
- Validation checks:
  - **Semantics**: checksum matches within tolerance.
  - **Performance**: speedup is measured with enough signal-to-noise to be meaningful.
- Optimization scales across **113 functions (53 TSVC + 60 vector)** without per-function prompt handcrafting:
  - Use **lightweight semantic contracts** (regex/structure matching) to cluster functions into a few classes.
  - Inject contract rules + required anchors into prompts.
  - Optionally upgrade to clang AST later.
- No silent fallbacks:
  - No "safety gate" that replaces model output with scalar/baseline code.
  - If code is wrong, it fails and iterates (up to `max_iterations`), producing diagnostics.

## Key Mechanism: Single-Binary A/B Test via Linker `--wrap`

Use `-Wl,--wrap,<symbol>` so both baseline and optimized live in the same binary:

- Baseline implementation becomes `__real_<func>`
- Optimized implementation is compiled as `__wrap_<func>`
- Runner calls both (or calls `<func>` and relies on `--wrap`) and compares:
  - checksum
  - runtime

Why:
- TSVC dispatches init/checksum by **string name**, and renaming the function breaks `initialise_arrays/calc_checksum`.
- `--wrap` allows keeping the canonical kernel name while still comparing baseline vs optimized code.

### `--wrap` Behavior PoC

Before relying on this mechanism, validate toolchain behavior on the target remote host.
This repo includes a PoC under `poc/tsvc_wrap/` with manual GCC/Clang link commands.

## TSVC Validation Design (53 kernels, TSVC_2/nonvec, skip s151/s152)

### Inputs
- `kernel_name`: like `s1113`

### Build Inputs (staged once per run or per iteration)
- TSVC sources from `TSVC_2/src` plus headers in `TSVC_2/src`
- Kernel body from `TSVC_2/nonvec/<kernel>.c`
- `opt.c` generated from model output:
  - includes `<riscv_vector.h>` and TSVC headers
  - defines `__wrap_<kernel>` (model function text renamed at first definition)
  - rewrites any `initialise_arrays(__func__)` / `calc_checksum(__func__)` to use the canonical kernel string (because wrapper changes `__func__`)
- `runner.c`:
  - calls baseline (`__real_...`) and optimized (`__wrap_...`) multiple times and measures time
  - prints JSON with checksum/time fields

### Global State Normalization
TSVC init does not necessarily overwrite every global array element for all kernels.
To guarantee A/B comparability, the runner must:

1. Call `init()` and `initialise_arrays(kernel_name)`
2. Snapshot all TSVC globals used by kernels (`a,b,c,d,e,x,aa,bb,cc,tt,flat_2d_array,indx,xx,...`)
3. Before each baseline/optimized invocation:
   - restore the snapshot
   - then call the function

Without this, checksum mismatches can appear even when optimized code is identical to baseline.

### Performance Measurement
The harness must:
- run `warmup_runs` and `test_runs` (configurable)
- measure each run using the TSVC `args_t` timestamps (or consistent high-res timers)
- report `original_time_ns` and `optimized_time_ns` and derived `speedup`

Important:
- If speedups cluster around 1.0 for most kernels, it can indicate:
  - test sizes too small
  - too few runs
  - timer resolution issues
  - high measurement noise or interference
  - overly aggressive remote overhead per test

## pgvector Validation Design (60 vector compute functions)

Target requirement is the same "function-name only" UX.

Design outline:
- Maintain a stable harness library that:
  - calls baseline vs optimized using `--wrap` (same A/B approach)
  - uses deterministic inputs, returns checksum
  - measures runtime with enough iterations
- Avoid per-function harness generation; instead:
  - central registry mapping function name -> signature metadata and a harness runner
  - if a signature is unknown, reject early

## Prompting: Contract-Based Scaling

### Contract Extraction (regex/structure)
Extract "semantic contracts" from original function text:
- `shift` (in-place, backward loop)
- `triangular` (guard `j < i` or equivalent)
- `row_update` (scalar `a[j]` with strided matrix read `M[j][i]`, updating `a[i]`)
- `indirect` (index arrays `indx[]`, pointers from `arg_info`)
- `reduction` (accumulator semantics)
- `fixed_index_dependency` (arr[i] reads arr[CONST_EXPR], but arr[CONST_EXPR] may be written when i hits that index)

Each contract emits:
- short rules injected into the optimization prompt
- **required anchors** (regex checks) to prevent the model from deleting critical semantics

### Anchor Enforcement Policy
- Anchor violations are treated as **semantic failures** immediately:
  - do not compile/run remotely
  - go straight into failure analysis + lesson extraction + retry (until `max_iterations`)

This is not a "safety gate fallback"; it is an early failure to save remote time.

### RVV Intrinsics Reference in Template
Keep a minimal, correct set of RVV 1.0 intrinsic signatures in the optimization template:
- emphasize that most operations require `vl`
- include common patterns: load/store, vv ops, vf ops, strided, gather

## Execution UX

### CLI: Suite Runs
- Provide a suite runner that:
  - runs all 53 TSVC kernels end-to-end
  - writes incremental `report.json`/`report.md` after each kernel
  - supports `--resume` to continue after interruption

### Artifacts
For each kernel + iteration store:
- prompt input/output
- generated `opt.c` / compile command
- remote stderr/stdout (compiler + runtime)
- validation JSON results

## Deletion Plan (post-migration)

Once this design is fully implemented and validated:
- delete per-function harness generation paths for TSVC and pgvector
- delete any fallback paths that silently replace model output
- keep only:
  - function-name dispatcher
  - contract extraction
  - wrap-based A/B validator(s)
  - suite runners and artifact reporting

