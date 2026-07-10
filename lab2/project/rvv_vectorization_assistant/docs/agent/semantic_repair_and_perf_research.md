# Validation Research Report (RVV-Specific)

This report summarizes **scalable** methods to improve:

- **Semantic repair** when RVV-optimized code fails checksum/contract checks.
- **Performance tuning** when semantics passes but speedup is below target.

Scope constraints:

- This project optimizes using **RVV C intrinsics** (`__riscv_*`) and validates on a **real RVV toolchain**.
- Any “IR-level equivalence” approach must **support RVV in LLVM IR**, including scalable vector types (`<vscale x ...>`) and/or RVV intrinsics (`llvm.riscv.*`). citeturn0search0

## Problem Pattern: Why Iteration Does Not Converge

In RVV function-only optimization, failures cluster into:

- **Compile failures**: invented intrinsics, wrong signatures (missing `vl`), wrong types.
- **Semantic failures**:
  - loop-carried dependencies incorrectly vectorized
  - tail handling mistakes (dim not multiple of VL)
  - reduction / floating-point reassociation changes
  - type conversion mistakes (half/float/double)
- **Performance failures**:
  - vectorization exists but does not reduce memory traffic or instruction count
  - overhead dominates (too many `vsetvl`, scalar fallback in hot path)

To converge reliably across **113 functions**, the system needs:

- better **failure classification**
- better **counterexample extraction**
- a **repair loop** that is targeted (compile vs semantic vs perf)
- stronger **contract/invariant extraction** so the model is not guessing

## Semantic Repair: Methods That Scale

### 1. IR-Level Equivalence Checking (Only If It Understands RVV)

Instead of relying only on numeric checksums, we can add an **equivalence checker** between baseline and optimized at an intermediate representation (IR) level.

Hard requirement for this repo:

- The equivalence checker must model **LLVM scalable vectors** and RVV-specific intrinsics (`llvm.riscv.*`) used when compiling RVV C intrinsics. citeturn0search0

Reality check:

- Many generic LLVM IR validators do not ship semantics for target-specific intrinsics. If `llvm.riscv.*` is treated as an opaque call, equivalence checking becomes inconclusive or unsafe.

Actionable plan (RVV-compatible options only):

- Prefer **dynamic counterexample-guided repair** (next section) as the default.
- Consider IR equivalence only after we confirm a validator can reason about RVV IR patterns we emit (scalable vector ops or RVV intrinsics), or we restrict the checked fragment to RVV-free IR.

### 2. Counterexample-Guided Repair (CEGIS-lite)

When checksum mismatches, make the feedback **actionable**:

- Run baseline + optimized on **multiple seeded inputs**.
- If mismatch, reduce to a **small failing configuration** (dim/iterations).
- Extract a **witness**:
  - first mismatching index
  - relevant slices of arrays around that index
  - VL used and tail mask decisions

Feed to the model:

- “At i=..., baseline produced ..., optimized produced ...”
- “Tail mask expected ... but your code ...”

This changes the iteration from “guess and retry” to “fix a concrete bug”.

### 3. Reduction Semantics (Must Be Treated As A Contract Class)

Many semantic failures are reductions.

Key point:

- If baseline semantics is **sequential order**, re-associating floating-point additions can change results.
- For RVV, reduction correctness must be treated as a **first-class contract**:
  - If strict order is required, prefer a correctness-first strategy (may be slower) that preserves accumulation order.
  - If order is not required, prefer RVV reductions but still enforce tail/mask correctness.

RVV ordered/unordered sum is explicitly specified:

- `vfredosum.vs`: ordered FP sum reduction (must sum in element order, matching a scalar loop order). citeturn0search1turn0search0
- `vfredusum.vs`: unordered FP sum reduction (reduction tree freedom; faster but can change numeric results). citeturn0search1turn0search0
- Widening forms exist: `vfwredosum.vs` / `vfwredusum.vs` (reduce to double-width accumulator). citeturn0search1turn0search0

Practical guidance for this repo:

- If a function is classified as **reduction_strict_order**, the optimizer should prefer an ordered reduction strategy (or keep scalar accumulation) to avoid checksum mismatches.
- If a function is classified as **reduction_unordered_ok**, prefer widening reductions (e.g., f32->f64) to reduce error while keeping performance.

### 4. Contracts and Required Anchors: Make Them Stronger (But Few)

The “contract” approach is the most scalable prompt technique, but contracts must be:

- few in number (cluster 113 functions into a small set)
- strong enough to prevent common semantic bugs

Examples:

- **triangular / loop-carried dependency**: force scalar implementation or require a documented transform (scan-like).
- **broadcast**: require `a0 = a[0]`-like anchors.
- **fixed index dependency**: require anchors referencing the fixed index (e.g., `a[0]`, `aa[j][i]`).

Importantly:

- Contracts should be **machine-checkable** (regex/AST) to avoid “LLM says it is correct”.

### 5. UB and Aliasing Hygiene

Semantic mismatches can be caused by undefined behavior (UB) or aliasing assumptions that change under vectorization.

Design:

- Conservatively propagate `restrict` only if present.
- Avoid type punning or invalid pointer casts (common in half/bit routines).
- Where possible, add invariants in the generated code (e.g., `__builtin_assume_aligned`) only when justified.

## Performance Tuning: Methods That Scale

### 1. Measure the Right Thing

Before iterating on performance, ensure timing is meaningful:

- warm-up runs, multiple trials, robust statistic (median)
- prevent dead-code elimination (already partly handled in harnesses)
- keep problem size large enough to amortize overhead
- for remote runs: pinning/isolating CPU is ideal; at minimum record the methodology per run

### 2. perf-Based Hotspot Feedback (What `rvv_intrinsics_optimizer_bak` Does)

The legacy code under `C:\workspace\pgpostgres\pgvector-0.8.0\rvv_intrinsics_optimizer_bak\validation` performs deep performance analysis using `perf`:

- It runs `perf record` to collect samples:
  - command shape:
    - `perf record -e <events> -F <freq> -o <perf_data_file> [-g] <executable>`
  - config-driven fields (see `performance_analyzer.py`):
    - `events` (default `cpu-clock`)
    - `sample_frequency` (default 1000)
    - `call_graph` (default true, adds `-g`)
    - `extra_record_options`
  - config schema used by the legacy code:
    - `performance_validation.perf_analysis.record.{events,sample_frequency,call_graph,output_suffix,extra_options}`
- Then it runs `perf annotate` to attribute samples to instructions:
  - command shape:
    - `perf annotate -i <perf_data_file> --stdio --symbol=<function_name> [extra_annotate_options]`
  - config schema:
    - `performance_validation.perf_analysis.annotate.extra_options`
  - It parses hotspot instruction lines and keeps only entries above 1% sample share.
  - It also records the “previous instruction” because `perf annotate` can suffer from skid/delay (the file explicitly warns about this).
- Separately, it measures wall-clock execution time by running the program multiple times and averaging.
- The legacy analyzer currently **does not auto-generate optimization suggestions**; it mainly produces `perf annotate` output + parsed hotspots for downstream consumers (e.g., an LLM stage).

Implications for *this* repo:

- We can feed `perf annotate` hotspots (top-N instruction lines + previous-instruction context) to the **performance_analysis** prompt to drive the next iteration with concrete evidence.
- This must be integrated carefully because `perf record` adds overhead; use it only when:
  - semantics already passes
  - and performance is below target (or when explicitly requested)
  - and the executable runs long enough to amortize sampling overhead

#### Landing in this repo (instruction-level attribution for LLM)

This repo integrates `perf record` + `perf annotate` specifically for **performance iteration**:

- Trigger: the orchestrator routes into **`PERFORMANCE_ANALYSIS`** only when:
  - checksum/semantic validation passes, and
  - `target_speedup > 1.0`, and
  - `speedup < target_speedup`
- Success criterion (configurable hard gate):
  - `vectorization.performance_hard_gate: true` makes `target_speedup` a **hard success gate**. When semantic passes but `speedup < target_speedup` at the final iteration, the pipeline ends in `ERROR` and reports `perf_not_met=true`.
  - When `vectorization.performance_hard_gate: false`, the pipeline can still finish as `COMPLETED`, but reports `perf_not_met=true` explicitly so suites can distinguish “semantic ok but perf not met”.
- Execution location: **remote RISC‑V host only** (via `remote/ssh_executor.py`).
- Commands (remote):
  - `perf record -e <events> -F <freq> -o <perf_data> [ -g ] -- <executable>`
  - `perf annotate -i <perf_data> --stdio --symbol=<symbol> ...`
    - pgvector: `<symbol> = <function_name>_optimized`
    - TSVC wrap: `<symbol> = __wrap_<kernel_name>`
- Config (see `config/config.yaml`):
  - `performance_validation.perf_analysis.enabled` (repo-configured; only triggers when semantic passes but perf is below target)
  - `performance_validation.perf_analysis.timeout_s`
  - `performance_validation.perf_analysis.record.*`
  - `performance_validation.perf_analysis.annotate.*`
  - `performance_validation.perf_analysis.parsing.*` (defaults to “hotspot > 1% + previous-instruction context”)
  - `vectorization.performance_hard_gate` (controls hard/soft perf gating and `perf_not_met` reporting)
- Parsing policy:
  - Keep only hotspot lines above `min_hotspot_percent` (default `1.0`).
  - Capture `previous_instruction` for each hotspot (to mitigate `perf annotate` skid/delay).
  - Cap hotspots to `max_hotspots` to keep LLM prompts bounded.
- Artifacts (per run/iteration):
  - `results/run_artifacts/<run_id>/.../performance_analysis/perf_annotate_output.txt` (full raw output)
  - `results/run_artifacts/<run_id>/.../performance_analysis/perf_hotspots.json` (structured hotspots for prompts)
  - `results/run_artifacts/<run_id>/.../performance_analysis/perf_metadata.json` (record/annotate commands, thresholds)
- Prompt injection:
  - The `performance_analysis` prompt receives compact `perf_hotspots` + `perf_metadata` (raw output stays on disk).

Note: perf sampling failure is treated as a **soft failure**: the stage continues and the LLM can still use existing evidence (assembly + vector-instruction counts).

#### TSVC: wrap-mode perf attribution

TSVC validation uses linker `--wrap` to substitute optimized code:

- The optimized function is compiled as `__wrap_<kernel>` (in `validation/tsvc_wrap_validator_tar.py`).
- For perf attribution, the assistant builds a dedicated profiling binary that **only runs `__wrap_<kernel>` repeatedly**, then runs:
  - `perf record ... -- <tsvc_wrap_profile>`
  - `perf annotate --symbol=__wrap_<kernel> ...`
- Perf profiling configuration lives under:
  - `performance_validation.perf_analysis.tsvc.*` in `config/config.yaml`

### 2. RVV Strip-Mining Template Quality

A large fraction of “slow RVV” comes from suboptimal strip-mining:

- too many `vsetvl` calls
- scalar remainder path dominates
- repeated address calculations inside the loop

Provide canonical templates per contract class:

- contiguous map
- fused multiply-add
- dot product / norm
- reduction to scalar

### 3. Instruction and Data Movement Minimization

Heuristics that usually help:

- keep accumulators in vector registers; avoid store/reload
- use fused ops (`vfmacc`) when possible
- choose SEW/LMUL to match data type and throughput
- avoid scalar extraction inside the loop

### 4. Feedback From Assembly

Use a performance-analysis stage that:

- counts vector instructions in the hot loop
- checks for scalarized library calls
- checks if compiler inserted spills due to excessive live ranges

Feed the model:

- the hot-loop assembly slice
- a short summary: “vector loads X, vector FMA Y, spills Z, branches W”
- optionally: `perf annotate` hotspots (instruction-level attribution), as described above

## Practical Next Steps (Implementation Candidates)

1. Add a **counterexample extractor** for semantic mismatch (first mismatch index + local slice dump + vl/tail decisions).
2. Expand the contract extractor to tag “reduction order required” vs “unordered ok”.
3. Improve performance analysis to use **assembly + perf hotspots** to produce mechanical edits:
   - reduce `vsetvl` frequency
   - remove scalar tail loops when a masked tail is legal
   - replace add+mul sequences with `vfmacc`
4. Only consider IR-level equivalence checking after confirming the chosen tool supports RVV IR constructs (`<vscale x ...>` and/or `llvm.riscv.*`). citeturn0search0

## References (RVV-Only)

- LLVM RISC-V Vector Extension: how RVV is represented in LLVM IR (scalable vectors, RVV intrinsics). citeturn0search0
