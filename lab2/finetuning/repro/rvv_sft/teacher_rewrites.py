from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Iterable, Sequence

from rvv_sft.config import ProjectConfig
from rvv_sft.generation_pipeline import _compile_feedback_error_excerpt, _evaluate_candidate_text
from rvv_sft.grounding import (
    extract_rvv_symbols,
    load_rvv_api_kb,
    render_grounding_block,
    select_seed_grounding,
)
from rvv_sft.io_utils import (
    normalize_code,
    read_json,
    read_jsonl,
    structural_fingerprint,
    write_json_atomic,
    write_jsonl_atomic,
)
from rvv_sft.models import CandidateRecord, SeedRecord, TeacherRewriteRecord
from rvv_sft.prompts import (
    _seed_has_fp,
    _seed_has_i64,
    prompt_profile_intrinsic_whitelist,
    render_compile_feedback_prompt,
    render_prompt,
)
from rvv_sft.providers import CodexProvider, error_is_rate_limited
from rvv_sft.seeds import load_curated_seeds
from rvv_sft.validation_templates import parse_function_signature
from rvv_sft.verification_pipeline import _verify_candidate, compile_check_candidate


TEACHER_SFT_ROOT_DIR = "rvv_sft_generation"
TEACHER_REWRITE_MANIFEST = "teacher_rewrites.jsonl"
TEACHER_REWRITE_CHECKPOINT = "teacher_rewrites.checkpoint.jsonl"
TEACHER_REWRITE_JOURNAL = "teacher_rewrites.journal.jsonl"
TEACHER_REWRITE_DISPATCH_LOG = "teacher_rewrites.dispatch.jsonl"
TEACHER_SUMMARY_NAME = "summary.json"
TEACHER_MAX_ACCEPTED_PER_SEED = 12
TEACHER_DEFAULT_MAX_RECIPE_COUNT = 10
TEACHER_TARGET_COUNT = 50_000
TEACHER_JOURNAL_COMPACT_INTERVAL = 256
TEACHER_DEFAULT_REQUESTS_PER_SECOND = 5.0
TEACHER_DEFAULT_MAX_ACTIVE_REQUESTS = 16
TEACHER_AUTOMATIC_MAX_INFLIGHT = 512
TEACHER_VERIFY_DEFAULT_PARALLEL_WORKERS = 64
TEACHER_VERIFY_MAX_REPAIR_ATTEMPTS = 2
TEACHER_VERIFY_REPAIR_MODES = ("verify_only", "repair_failed")
TEACHER_DISPATCH_JITTER_TOLERANCE_S = 0.01
BRONZE_MIN_DIFFERENTIAL_RATE = 0.85
STRICT_STRIDE_NAME_RE = re.compile(r"\b(stride|step|pitch|ld|lda|ldb|ldc|inc)\b", re.IGNORECASE)
STRICT_STRIDE_USE_RE = re.compile(
    r"(?:\b[a-zA-Z_]\w*\s*\[\s*[^\]]*\b(stride|step|pitch|ld|lda|ldb|ldc|inc)\b[^\]]*\])|"
    r"(?:\*\s*(stride|step|pitch|ld|lda|ldb|ldc|inc)\b)"
)
RECIPE_IDS = (
    "grounded_direct_v1",
    "whitelist_strict_v1",
    "skeleton_first_v1",
    "minimal_main_loop_v1",
    "spill_safe_v1",
    "profile_specialized_v1",
    "signature_locked_retry_v1",
    "compile_feedback_retry_v1",
    "invalid_symbol_blacklist_retry_v1",
    "typed_lane_retry_v1",
)
REWRITE_SOURCE_PRIORITY = {
    "selected_pair": 0,
    "canonical_rewrite": 1,
    "compile_pass_candidate": 2,
    "teacher_rewrite": 3,
}
REWRITE_TIER_PRIORITY = {"gold": 0, "silver": 1, "bronze": 2, "pending": 3}
TEACHER_VERIFY_METADATA_PREFIX = "verification_"
BUCKET_MULTIPLIERS = {
    "vec1d_int": 1.0,
    "vec1d_fp": 1.8,
    "mat2d_int": 1.1,
    "mat2d_fp": 2.0,
}


def _default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("teacher_rvv_sft_%Y%m%dT%H%M%SZ")


@dataclass(frozen=True)
class DispatchPermit:
    dispatched_at: str
    dispatch_monotonic_s: float
    dispatch_elapsed_s: float


class StrictCadenceRequestScheduler:
    def __init__(
        self,
        requests_per_second: float,
        *,
        max_active_requests: int | None = None,
    ) -> None:
        self.requests_per_second = max(0.0, float(requests_per_second))
        self.interval_s = 0.0 if self.requests_per_second <= 0.0 else 1.0 / self.requests_per_second
        self.next_dispatch_monotonic_s: float | None = None
        self.max_active_requests = (
            max(1, int(max_active_requests))
            if max_active_requests is not None and int(max_active_requests) > 0
            else None
        )
        self.active_requests = 0
        self.condition = threading.Condition()
        self.started_monotonic_s = time.monotonic()

    def acquire(
        self,
        *,
        sample_id: str,
        recipe_id: str,
        prompt_length: int,
        dispatch_callback: Callable[..., bool],
        cancel_check: Callable[[], bool] | None = None,
    ) -> bool:
        if self.interval_s <= 0.0 and self.max_active_requests is None:
            if cancel_check is not None and cancel_check():
                return False
            permit = self._make_permit()
            return self._commit_dispatch(
                permit=permit,
                sample_id=sample_id,
                recipe_id=recipe_id,
                prompt_length=prompt_length,
                dispatch_callback=dispatch_callback,
            )
        while True:
            if cancel_check is not None and cancel_check():
                return False
            with self.condition:
                now = time.monotonic()
                if self.next_dispatch_monotonic_s is None:
                    self.next_dispatch_monotonic_s = now
                delay = float(self.next_dispatch_monotonic_s) - now
                active_blocked = (
                    self.max_active_requests is not None
                    and self.active_requests >= self.max_active_requests
                )
                if delay <= 0.0 and not active_blocked:
                    dispatch_monotonic_s = max(now, float(self.next_dispatch_monotonic_s))
                    self.next_dispatch_monotonic_s = dispatch_monotonic_s + self.interval_s
                    self.active_requests += 1
                    permit = self._make_permit(dispatch_monotonic_s=dispatch_monotonic_s)
                    try:
                        committed = self._commit_dispatch(
                            permit=permit,
                            sample_id=sample_id,
                            recipe_id=recipe_id,
                            prompt_length=prompt_length,
                            dispatch_callback=dispatch_callback,
                        )
                        if not committed:
                            self.active_requests = max(0, self.active_requests - 1)
                            self.condition.notify_all()
                        return committed
                    except BaseException:
                        self.active_requests = max(0, self.active_requests - 1)
                        self.condition.notify_all()
                        raise
                wait_timeout: float | None
                if delay > 0.0:
                    wait_timeout = delay
                elif active_blocked:
                    wait_timeout = None
                else:
                    wait_timeout = 0.0
                if cancel_check is not None:
                    if wait_timeout is None:
                        wait_timeout = 0.05
                    else:
                        wait_timeout = min(wait_timeout, 0.05)
                self.condition.wait(wait_timeout)

    def _make_permit(self, *, dispatch_monotonic_s: float | None = None) -> DispatchPermit:
        actual_monotonic_s = time.monotonic() if dispatch_monotonic_s is None else dispatch_monotonic_s
        return DispatchPermit(
            dispatched_at=datetime.now(timezone.utc).isoformat(),
            dispatch_monotonic_s=actual_monotonic_s,
            dispatch_elapsed_s=round(actual_monotonic_s - self.started_monotonic_s, 6),
        )

    def _commit_dispatch(
        self,
        *,
        permit: DispatchPermit,
        sample_id: str,
        recipe_id: str,
        prompt_length: int,
        dispatch_callback: Callable[..., bool],
    ) -> bool:
        return bool(
            dispatch_callback(
                sample_id=sample_id,
                recipe_id=recipe_id,
                prompt_length=prompt_length,
                dispatched_at=permit.dispatched_at,
                dispatch_monotonic_s=permit.dispatch_monotonic_s,
                dispatch_elapsed_s=permit.dispatch_elapsed_s,
            )
        )

    def release(self) -> None:
        with self.condition:
            self.active_requests = max(0, self.active_requests - 1)
            self.condition.notify_all()


def _automatic_teacher_worker_count(
    pending_seed_count: int,
    *,
    request_rate_per_second: float,
    timeout_s: int,
    max_active_requests: int | None = None,
) -> int:
    if pending_seed_count <= 0:
        return 1
    if max_active_requests is not None and max_active_requests > 0:
        return max(1, min(pending_seed_count, max_active_requests, TEACHER_AUTOMATIC_MAX_INFLIGHT))
    timeout_window_s = min(max(float(timeout_s), 1.0), 60.0)
    target = max(16, math.ceil(max(request_rate_per_second, 1.0) * timeout_window_s))
    return max(1, min(pending_seed_count, target, TEACHER_AUTOMATIC_MAX_INFLIGHT))


def teacher_run_dir(config: ProjectConfig, run_id: str) -> Path:
    return config.root_dir / "data" / TEACHER_SFT_ROOT_DIR / run_id


def teacher_manifest_path(config: ProjectConfig, run_id: str) -> Path:
    return teacher_run_dir(config, run_id) / TEACHER_REWRITE_MANIFEST


def teacher_journal_path(config: ProjectConfig, run_id: str) -> Path:
    return teacher_run_dir(config, run_id) / TEACHER_REWRITE_JOURNAL


def teacher_checkpoint_path(config: ProjectConfig, run_id: str) -> Path:
    return teacher_run_dir(config, run_id) / TEACHER_REWRITE_CHECKPOINT


def teacher_summary_path(config: ProjectConfig, run_id: str) -> Path:
    return teacher_run_dir(config, run_id) / TEACHER_SUMMARY_NAME


def teacher_dispatch_log_path(config: ProjectConfig, run_id: str) -> Path:
    return teacher_run_dir(config, run_id) / TEACHER_REWRITE_DISPATCH_LOG


def load_teacher_rewrite_records(config: ProjectConfig, run_id: str) -> list[TeacherRewriteRecord]:
    records_by_key: dict[str, TeacherRewriteRecord] = {}
    for path in (
        teacher_checkpoint_path(config, run_id),
        teacher_manifest_path(config, run_id),
        teacher_journal_path(config, run_id),
    ):
        for item in read_jsonl(path):
            record = TeacherRewriteRecord.from_dict(item)
            records_by_key[f"{record.sample_id}::{record.recipe_id}"] = record
    return [
        records_by_key[key]
        for key in sorted(records_by_key, key=lambda item: tuple(item.split("::", 1)))
    ]


def _append_teacher_dispatch_log(
    config: ProjectConfig,
    run_id: str,
    entries: Sequence[dict[str, Any]],
) -> None:
    if not entries:
        return
    path = teacher_dispatch_log_path(config, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _restore_dispatch_summary_fields(config: ProjectConfig, run_id: str) -> dict[str, Any]:
    summary_path = teacher_summary_path(config, run_id)
    if not summary_path.exists():
        return {}
    try:
        payload = read_json(summary_path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}
    restored: dict[str, Any] = {}
    for key in (
        "dispatch_count",
        "dispatch_first_at",
        "dispatch_last_at",
        "dispatch_window_s",
        "peak_inflight_request_count",
        "min_dispatch_delta_s",
        "dispatch_gap_violation_count",
        "aborted_at_dispatch_count",
    ):
        if key in payload:
            restored[key] = payload[key]
    return restored


def _dispatch_window_seconds(first_at: str, last_at: str) -> float | None:
    if not first_at or not last_at:
        return None
    try:
        first = datetime.fromisoformat(first_at)
        last = datetime.fromisoformat(last_at)
    except ValueError:
        return None
    return round(max(0.0, (last - first).total_seconds()), 6)


def _generation_result_is_rate_limited(result: Any) -> bool:
    metadata = getattr(result, "metadata", {}) or {}
    if bool(metadata.get("rate_limited")):
        return True
    return error_is_rate_limited(getattr(result, "error", ""))


def teacher_profile_bucket(seed: SeedRecord) -> tuple[str, bool]:
    validation = dict(seed.validation)
    generator_profile = str(validation.get("generator_profile", "") or "")
    shape_profile = str(validation.get("shape_profile", "") or "")
    type_profile = str(validation.get("type_profile", "") or "")
    benchmark_profile = str(validation.get("benchmark_profile", "") or "")

    if generator_profile in {"vec1d_int_family", "fixed_table_int_family"}:
        bucket = "vec1d_int"
    elif generator_profile == "vec1d_fp_family":
        bucket = "vec1d_fp"
    elif generator_profile in {"mat2d_flat_int_family", "mat2d_vla_int_family"}:
        bucket = "mat2d_int"
    elif generator_profile in {"mat2d_flat_fp_family", "mat2d_vla_fp_family"}:
        bucket = "mat2d_fp"
    elif shape_profile.startswith("mat2d"):
        bucket = "mat2d_fp" if ("fp" in type_profile or _seed_has_fp(seed)) else "mat2d_int"
    else:
        bucket = "vec1d_fp" if ("fp" in type_profile or _seed_has_fp(seed)) else "vec1d_int"

    signature = parse_function_signature(seed.seed_code)
    has_stride_argument = bool(
        signature is not None and any(STRICT_STRIDE_NAME_RE.search(argument.name) for argument in signature.arguments)
    )
    is_strided = benchmark_profile == "stride_scan" or has_stride_argument or bool(
        STRICT_STRIDE_USE_RE.search(seed.seed_code)
    )
    return bucket, is_strided


def compute_rewrite_bucket_targets(
    seeds: Sequence[SeedRecord],
    *,
    target_count: int = TEACHER_TARGET_COUNT,
    max_per_seed: int = TEACHER_MAX_ACCEPTED_PER_SEED,
) -> dict[str, int]:
    counts = Counter(bucket for bucket, _ in (teacher_profile_bucket(seed) for seed in seeds))
    weighted_total = sum(counts[bucket] * BUCKET_MULTIPLIERS[bucket] for bucket in BUCKET_MULTIPLIERS if counts[bucket])
    if weighted_total <= 0:
        return {bucket: 0 for bucket in BUCKET_MULTIPLIERS}
    allocated: dict[str, int] = {}
    for bucket, multiplier in BUCKET_MULTIPLIERS.items():
        seed_count = counts.get(bucket, 0)
        raw_target = round(target_count * (seed_count * multiplier) / weighted_total) if seed_count else 0
        allocated[bucket] = min(raw_target, seed_count * max_per_seed)
    remaining = target_count - sum(allocated.values())
    while remaining > 0:
        capacities = {
            bucket: max(counts.get(bucket, 0) * max_per_seed - allocated[bucket], 0)
            for bucket in BUCKET_MULTIPLIERS
        }
        bucket = max(capacities, key=lambda item: (capacities[item], counts.get(item, 0), BUCKET_MULTIPLIERS[item]))
        if capacities[bucket] <= 0:
            break
        allocated[bucket] += 1
        remaining -= 1
    return allocated


def _strided_bucket_minimum(seed_count: int, max_per_seed: int) -> int:
    return max(1, round(seed_count * max_per_seed * 0.15))


def recipe_ids() -> tuple[str, ...]:
    return RECIPE_IDS


def active_recipe_ids(max_recipe_count: int | None = None) -> tuple[str, ...]:
    if max_recipe_count is None or max_recipe_count <= 0:
        return RECIPE_IDS
    return RECIPE_IDS[: min(len(RECIPE_IDS), max_recipe_count)]


def resolve_teacher_verify_repair_policy(
    repair_mode: str,
    repair_attempts: int,
) -> tuple[str, int]:
    normalized_mode = str(repair_mode).strip()
    requested_attempts = max(0, int(repair_attempts))
    if normalized_mode not in TEACHER_VERIFY_REPAIR_MODES:
        raise ValueError(f"unsupported teacher verify repair mode: {normalized_mode}")
    if normalized_mode == "verify_only":
        if requested_attempts != 0:
            raise ValueError("repair_attempts must be 0 when repair_mode=verify_only")
        return normalized_mode, 0
    resolved_attempts = requested_attempts or TEACHER_VERIFY_MAX_REPAIR_ATTEMPTS
    return normalized_mode, min(TEACHER_VERIFY_MAX_REPAIR_ATTEMPTS, resolved_attempts)


def _type_lane_instruction(seed: SeedRecord) -> str:
    if _seed_has_fp(seed):
        return (
            "Typed lane retry guidance:\n"
            "- Use floating-point lane types only.\n"
            "- Copy e32m1 float intrinsic spellings exactly and do not emit integer lane ops.\n"
        )
    if _seed_has_i64(seed):
        return (
            "Typed lane retry guidance:\n"
            "- Use 64-bit integer lane types only.\n"
            "- Copy e64m1 intrinsic spellings exactly and do not downcast to 32-bit vector lanes.\n"
        )
    return (
        "Typed lane retry guidance:\n"
        "- Use 32-bit integer lane types only.\n"
        "- Copy e32m1 integer intrinsic spellings exactly and do not switch to float lanes.\n"
    )


def _teacher_hard_constraint_block() -> str:
    return (
        "Teacher generation hard constraints:\n"
        "- This prompt is generating RVV SFT teacher data, so fake optimization is invalid.\n"
        "- The dominant throughput loop must directly use __riscv_* intrinsics on the main data path.\n"
        "- The core loop must perform real RVV load/compute/store or reduction work, not just setup code or a decorative intrinsic call.\n"
        "- Do not keep the original scalar main loop as the primary implementation and place RVV code outside that loop.\n"
        "- Scalar code may remain only for tails, boundary handling, final scalar extraction, or unavoidable per-lane correction after an RVV load/store path.\n"
    )


def _recipe_suffix(recipe_id: str, seed: SeedRecord, bucket: str, is_strided: bool) -> str:
    profile_line = f"Teacher recipe: {recipe_id}\nBucket: {bucket}\nIs strided: {'yes' if is_strided else 'no'}\n"
    if recipe_id == "grounded_direct_v1":
        return profile_line
    if recipe_id == "whitelist_strict_v1":
        return (
            profile_line
            + "Strict whitelist mode:\n"
            "- Every __riscv_* identifier must be copied verbatim from the whitelist or grounding block.\n"
            "- Do not emit any extra helper API, pseudo intrinsic, macro, or typedef.\n"
        )
    if recipe_id == "skeleton_first_v1":
        return (
            profile_line
            + "Skeleton-first mode:\n"
            "- Start from a single RVV main loop skeleton, then adapt scalar indexing and scalar cleanup only.\n"
            "- Prefer the fixed official spellings shown in the prompt.\n"
        )
    if recipe_id == "minimal_main_loop_v1":
        return (
            profile_line
            + "Minimal main loop mode:\n"
            "- Emit the smallest correct RVV main loop possible.\n"
            "- Keep setup, tails, and scalar bookkeeping minimal.\n"
        )
    if recipe_id == "spill_safe_v1":
        return (
            profile_line
            + "Spill-safe mode:\n"
            "- If vector compare or masked logic is awkward, spill lanes to a scalar buffer and finish per-lane scalar correction.\n"
            "- Prefer compile-safe code over aggressive vectorization.\n"
        )
    if recipe_id == "profile_specialized_v1":
        specialized = {
            "vec1d_int": "Use contiguous integer load/compute/store as the dominant path.",
            "vec1d_fp": "Use contiguous floating-point load/compute/store as the dominant path.",
            "mat2d_int": "Vectorize the innermost contiguous matrix dimension only.",
            "mat2d_fp": "Vectorize the innermost contiguous floating-point matrix dimension only.",
        }
        return profile_line + f"Profile-specialized mode:\n- {specialized[bucket]}\n"
    if recipe_id == "typed_lane_retry_v1":
        return profile_line + _type_lane_instruction(seed)
    return profile_line


def _last_unknown_symbols(attempts: Iterable[TeacherRewriteRecord]) -> tuple[str, ...]:
    symbols: list[str] = []
    for item in attempts:
        symbols.extend(item.unknown_rvv_symbols)
    return tuple(dict.fromkeys(symbol for symbol in symbols if symbol))


def _last_failure(attempts: Sequence[TeacherRewriteRecord]) -> TeacherRewriteRecord | None:
    if not attempts:
        return None
    return attempts[-1]


def render_teacher_recipe_prompt(
    seed: SeedRecord,
    *,
    recipe_id: str,
    grounding_block: str,
    prompt_profile: str,
    intrinsic_whitelist: tuple[str, ...] | list[str],
    prior_attempts: Sequence[TeacherRewriteRecord],
) -> str:
    bucket, is_strided = teacher_profile_bucket(seed)
    hard_constraints = _teacher_hard_constraint_block()
    if recipe_id in RECIPE_IDS[:6]:
        return (
            render_prompt(
                seed,
                grounding_block=grounding_block,
                prompt_profile=prompt_profile,
                intrinsic_whitelist=intrinsic_whitelist,
            )
            + "\n"
            + hard_constraints
            + _recipe_suffix(recipe_id, seed, bucket, is_strided)
        )

    last_attempt = _last_failure(prior_attempts)
    previous_candidate = last_attempt.response if last_attempt is not None else ""
    failure_stage = last_attempt.static_gate_status if last_attempt is not None else "compile_fail"
    failure_reason = last_attempt.static_gate_reason if last_attempt is not None else "other_compile_error"
    invalid_symbols = _last_unknown_symbols(prior_attempts)
    diagnostics = failure_reason or "previous attempt did not pass the static RVV gate"
    if invalid_symbols:
        diagnostics = f"{diagnostics}\nunknown RVV symbols: {', '.join(invalid_symbols)}"
    prompt = render_compile_feedback_prompt(
        seed=seed,
        previous_candidate=previous_candidate,
        compile_feedback=diagnostics,
        retry_index=max(1, len(prior_attempts)),
        failure_stage=failure_stage,
        failure_reason=failure_reason,
        grounding_block=grounding_block,
        prompt_profile=prompt_profile,
        intrinsic_whitelist=intrinsic_whitelist,
        invalid_symbols=invalid_symbols if recipe_id in {"invalid_symbol_blacklist_retry_v1", "typed_lane_retry_v1"} else (),
    )
    if recipe_id == "typed_lane_retry_v1":
        prompt += "\n" + _type_lane_instruction(seed)
    return prompt + "\n" + hard_constraints + _recipe_suffix(recipe_id, seed, bucket, is_strided)


def _teacher_record_key(sample_id: str, recipe_id: str) -> str:
    return f"{sample_id}::{recipe_id}"


def _teacher_seed_done(
    records: Sequence[TeacherRewriteRecord],
    *,
    max_accepted_per_seed: int,
    active_recipes: Sequence[str],
) -> bool:
    accepted = sum(1 for record in records if record.static_gate_status == "accepted")
    active_recipe_set = set(active_recipes)
    attempted_recipes = {record.recipe_id for record in records if record.recipe_id in active_recipe_set}
    return accepted >= max_accepted_per_seed or attempted_recipes >= active_recipe_set


def _normalize_teacher_retry_failure_statuses(statuses: Sequence[str] | None) -> tuple[str, ...]:
    normalized = tuple(
        dict.fromkeys(
            str(item).strip()
            for item in (statuses or ("provider_error",))
            if str(item).strip()
        )
    )
    if not normalized:
        raise ValueError("retry failure statuses must not be empty")
    return normalized


def _teacher_retryable_recipe_ids(
    records: Sequence[TeacherRewriteRecord],
    *,
    active_recipes: Sequence[str],
    retry_failure_statuses: Sequence[str],
) -> tuple[str, ...]:
    active_recipe_set = set(active_recipes)
    retryable_statuses = set(retry_failure_statuses)
    has_success = any(
        record.recipe_id in active_recipe_set and record.static_gate_status in {"accepted", "duplicate"}
        for record in records
    )
    if has_success:
        return ()
    return tuple(
        dict.fromkeys(
            record.recipe_id
            for record in records
            if record.recipe_id in active_recipe_set and record.static_gate_status in retryable_statuses
        )
    )


def _teacher_records_match_for_verification(
    source_record: TeacherRewriteRecord,
    verify_record: TeacherRewriteRecord,
) -> bool:
    source_fingerprint = str(source_record.structural_fingerprint or "").strip()
    verify_fingerprint = str(verify_record.structural_fingerprint or "").strip()
    if source_fingerprint and verify_fingerprint:
        return source_fingerprint == verify_fingerprint
    return normalize_code(source_record.response) == normalize_code(verify_record.response)


def _merge_teacher_verification_fields(
    source_record: TeacherRewriteRecord,
    verify_record: TeacherRewriteRecord | None,
) -> tuple[TeacherRewriteRecord, dict[str, int]]:
    merged = deepcopy(source_record)
    stats = {
        "preserved_compile_count": 0,
        "preserved_differential_count": 0,
        "preserved_benchmark_count": 0,
        "preserved_tier_count": 0,
        "dropped_stale_verification_count": 0,
    }
    if verify_record is None:
        return merged, stats
    if not _teacher_records_match_for_verification(source_record, verify_record):
        stats["dropped_stale_verification_count"] = 1
        return merged, stats
    merged.metadata = {
        **deepcopy(source_record.metadata),
        **{
            str(key): deepcopy(value)
            for key, value in dict(verify_record.metadata).items()
            if str(key).startswith(TEACHER_VERIFY_METADATA_PREFIX)
        },
    }
    if verify_record.compile_verification is not None:
        merged.compile_verification = verify_record.compile_verification
        stats["preserved_compile_count"] = 1
    if verify_record.differential_verification is not None:
        merged.differential_verification = verify_record.differential_verification
        stats["preserved_differential_count"] = 1
    if verify_record.benchmark_audit_verification is not None:
        merged.benchmark_audit_verification = verify_record.benchmark_audit_verification
        stats["preserved_benchmark_count"] = 1
    if verify_record.rewrite_quality_tier != "pending":
        merged.rewrite_quality_tier = verify_record.rewrite_quality_tier
        stats["preserved_tier_count"] = 1
    return merged, stats


def sync_teacher_verify_run(
    config: ProjectConfig,
    *,
    source_run_id: str,
    verify_run_id: str,
) -> dict[str, Any]:
    source_records = {
        _teacher_record_key(item.sample_id, item.recipe_id): item
        for item in load_teacher_rewrite_records(config, source_run_id)
    }
    verify_records = {
        _teacher_record_key(item.sample_id, item.recipe_id): item
        for item in load_teacher_rewrite_records(config, verify_run_id)
    }
    merged_records: dict[str, TeacherRewriteRecord] = {}
    stats = Counter()
    for key in sorted(set(source_records) | set(verify_records), key=lambda item: tuple(item.split("::", 1))):
        source_record = source_records.get(key)
        verify_record = verify_records.get(key)
        if source_record is None and verify_record is None:
            continue
        if source_record is None:
            merged_records[key] = deepcopy(verify_record)
            continue
        merged, merge_stats = _merge_teacher_verification_fields(source_record, verify_record)
        merged_records[key] = merged
        stats.update(merge_stats)
    _compact_teacher_records(config, verify_run_id, merged_records)
    sample_ids = sorted({item.sample_id for item in merged_records.values()})
    active_recipes = tuple(sorted({item.recipe_id for item in merged_records.values()})) or recipe_ids()
    _write_summary(
        config,
        verify_run_id,
        merged_records,
        seed_sample_ids=sample_ids,
        seed_count=len(sample_ids),
        skipped_seed_count=0,
        max_accepted_per_seed=TEACHER_MAX_ACCEPTED_PER_SEED,
        active_recipes=active_recipes,
        restored_record_count=len(merged_records),
        extra_summary=_restore_verify_summary_fields(config, verify_run_id),
    )
    accepted_count = sum(1 for item in merged_records.values() if item.static_gate_status == "accepted")
    return {
        "src_run": source_run_id,
        "verify_run": verify_run_id,
        "source_record_count": len(source_records),
        "verify_record_count": len(verify_records),
        "merged_record_count": len(merged_records),
        "accepted_count": accepted_count,
        "manifest_path": str(teacher_manifest_path(config, verify_run_id).relative_to(config.root_dir)),
        "checkpoint_path": str(teacher_checkpoint_path(config, verify_run_id).relative_to(config.root_dir)),
        "preserved_compile_count": int(stats.get("preserved_compile_count", 0)),
        "preserved_differential_count": int(stats.get("preserved_differential_count", 0)),
        "preserved_benchmark_count": int(stats.get("preserved_benchmark_count", 0)),
        "preserved_tier_count": int(stats.get("preserved_tier_count", 0)),
        "dropped_stale_verification_count": int(stats.get("dropped_stale_verification_count", 0)),
    }


def prepare_local_teacher_verification_record(
    record: TeacherRewriteRecord,
    *,
    stage: str,
    riscv_cc: str,
    qemu_bin: str,
    qemu_cpu: str,
    enable_benchmark: bool,
) -> TeacherRewriteRecord:
    if stage not in {"compile_only", "differential", "benchmark_audit"}:
        raise ValueError(f"unsupported local teacher verification stage: {stage}")
    prepared = deepcopy(record)
    validation = dict(prepared.validation)
    validation["source_template_id"] = str(validation.get("template_id", "") or "")
    validation["template_id"] = "compile_only_fallback"
    compile_only_template = (
        f"{riscv_cc} -O3 -static {{march}} {{mabi}} -std=c11 -I. -c candidate_unit.c -o {{object_path}}"
    )
    linked_template = (
        f"{riscv_cc} -O3 -static {{march}} {{mabi}} -std=c11 -I. "
        "candidate_unit.c reference_unit.c validation_driver.c validation_runtime.c "
        "-lm -o {binary_path}"
    )
    test_template = f"{qemu_bin} -cpu {qemu_cpu} ./candidate.bin --mode test"
    benchmark_template = f"{qemu_bin} -cpu {qemu_cpu} ./candidate.bin --mode benchmark"
    if stage == "compile_only":
        validation["validation_tier"] = "compile_only"
        validation["compile_command_template"] = compile_only_template
        validation["test_command_template"] = ""
        validation["benchmark_command_template"] = ""
    elif stage == "differential":
        validation["validation_tier"] = "differential"
        validation["compile_command_template"] = linked_template
        validation["test_command_template"] = test_template
        validation["benchmark_command_template"] = ""
    else:
        validation["validation_tier"] = "benchmarked" if enable_benchmark else "differential"
        validation["compile_command_template"] = linked_template
        validation["test_command_template"] = test_template
        validation["benchmark_command_template"] = benchmark_template if enable_benchmark else ""
    prepared.validation = validation
    return prepared


def _append_teacher_journal(
    config: ProjectConfig,
    run_id: str,
    records: Sequence[TeacherRewriteRecord],
) -> None:
    if not records:
        return
    path = teacher_journal_path(config, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _teacher_manifest_record(record: TeacherRewriteRecord) -> bool:
    return record.static_gate_status in {"accepted", "duplicate"}


def _persist_teacher_records(config: ProjectConfig, run_id: str, records_by_key: dict[str, TeacherRewriteRecord]) -> None:
    ordered = [
        records_by_key[key]
        for key in sorted(records_by_key, key=lambda item: tuple(item.split("::", 1)))
    ]
    write_jsonl_atomic(
        teacher_manifest_path(config, run_id),
        [item.to_dict() for item in ordered if _teacher_manifest_record(item)],
    )
    write_jsonl_atomic(teacher_checkpoint_path(config, run_id), [item.to_dict() for item in ordered])


def _compact_teacher_records(config: ProjectConfig, run_id: str, records_by_key: dict[str, TeacherRewriteRecord]) -> None:
    _persist_teacher_records(config, run_id, records_by_key)
    journal_path = teacher_journal_path(config, run_id)
    if journal_path.exists():
        journal_path.unlink()


def _seed_progress_counts(
    sample_ids: Sequence[str],
    records_by_key: dict[str, TeacherRewriteRecord],
    *,
    max_accepted_per_seed: int,
    active_recipes: Sequence[str],
) -> dict[str, int]:
    records_by_sample: dict[str, list[TeacherRewriteRecord]] = defaultdict(list)
    for record in records_by_key.values():
        records_by_sample[record.sample_id].append(record)

    active_recipe_set = set(active_recipes)
    completed_seed_count = 0
    partial_seed_count = 0
    pending_seed_count = 0
    pending_recipe_count = 0
    for sample_id in sample_ids:
        existing = records_by_sample.get(sample_id, [])
        attempted_recipes = {record.recipe_id for record in existing if record.recipe_id in active_recipe_set}
        if _teacher_seed_done(
            existing,
            max_accepted_per_seed=max_accepted_per_seed,
            active_recipes=active_recipes,
        ):
            completed_seed_count += 1
            continue
        if attempted_recipes:
            partial_seed_count += 1
        else:
            pending_seed_count += 1
        pending_recipe_count += max(0, len(active_recipes) - len(attempted_recipes))
    return {
        "completed_seed_count": completed_seed_count,
        "partial_seed_count": partial_seed_count,
        "pending_seed_count": pending_seed_count,
        "pending_recipe_count": pending_recipe_count,
    }


def _verification_result_counts(records: Sequence[TeacherRewriteRecord]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for record in records:
        if record.compile_verification is not None:
            counts["compile_pass" if record.compile_verification.compile_pass else "compile_fail"] += 1
        if record.differential_verification is not None:
            differential_pass = (
                record.differential_verification.compile_pass is not False
                and record.differential_verification.test_pass is not False
            )
            counts["differential_pass" if differential_pass else "differential_fail"] += 1
        if record.benchmark_audit_verification is not None:
            counts["benchmark_pass" if record.benchmark_audit_verification.benchmark_pass else "benchmark_fail"] += 1
    return dict(counts)


def _restore_verify_summary_fields(config: ProjectConfig, run_id: str) -> dict[str, Any]:
    summary_path = teacher_summary_path(config, run_id)
    if not summary_path.exists():
        return {}
    try:
        payload = read_json(summary_path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}
    restored: dict[str, Any] = {}
    for key in (
        "stage",
        "parallel_workers",
        "repair_mode",
        "repair_attempts",
    ):
        if key in payload:
            restored[key] = payload[key]
    return restored


def _verification_repair_history(record: TeacherRewriteRecord) -> list[dict[str, Any]]:
    return [
        item
        for item in list(record.metadata.get("verification_repairs", []) or [])
        if isinstance(item, dict)
    ]


def _remaining_teacher_verification_repairs(
    record: TeacherRewriteRecord,
    *,
    repair_attempts: int,
) -> int:
    return max(0, int(repair_attempts) - len(_verification_repair_history(record)))


def _record_has_failed_compile_verification(record: TeacherRewriteRecord) -> bool:
    return record.compile_verification is not None and not record.compile_verification.compile_pass


def _record_has_failed_differential_verification(record: TeacherRewriteRecord) -> bool:
    return record.differential_verification is not None and (
        record.differential_verification.compile_pass is False
        or record.differential_verification.test_pass is False
    )


def _should_retry_teacher_verification_record(
    record: TeacherRewriteRecord,
    *,
    stage: str,
    repair_mode: str,
    repair_attempts: int,
) -> bool:
    if repair_mode != "repair_failed":
        return False
    if _remaining_teacher_verification_repairs(record, repair_attempts=repair_attempts) <= 0:
        return False
    if stage == "compile_only":
        return _record_has_failed_compile_verification(record)
    if stage == "differential":
        return _record_has_failed_differential_verification(record)
    return False


def _write_summary(
    config: ProjectConfig,
    run_id: str,
    records_by_key: dict[str, TeacherRewriteRecord],
    *,
    seed_sample_ids: Sequence[str] | None = None,
    seed_count: int,
    skipped_seed_count: int,
    max_accepted_per_seed: int,
    active_recipes: Sequence[str],
    restored_record_count: int = 0,
    extra_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sample_ids = (
        list(seed_sample_ids)
        if seed_sample_ids is not None
        else sorted({item.sample_id for item in records_by_key.values()})
    )
    sample_id_set = set(sample_ids)
    if seed_sample_ids is None:
        records = list(records_by_key.values())
    else:
        records = [
            item
            for item in records_by_key.values()
            if item.sample_id in sample_id_set
        ]
    accepted_records = [item for item in records if item.static_gate_status == "accepted"]
    seed_progress = _seed_progress_counts(
        sample_ids,
        records_by_key,
        max_accepted_per_seed=max_accepted_per_seed,
        active_recipes=active_recipes,
    )
    summary = {
        "run_id": run_id,
        "output_dir": str(teacher_run_dir(config, run_id).relative_to(config.root_dir)),
        "manifest_path": str(teacher_manifest_path(config, run_id).relative_to(config.root_dir)),
        "checkpoint_path": str(teacher_checkpoint_path(config, run_id).relative_to(config.root_dir)),
        "journal_path": str(teacher_journal_path(config, run_id).relative_to(config.root_dir)),
        "resume_enabled": True,
        "checkpoint_format": "manifest_plus_checkpoint_plus_journal_v2",
        "restored_record_count": restored_record_count,
        "record_count": len(records),
        "accepted_count": len(accepted_records),
        "seed_count": seed_count,
        "skipped_seed_count": skipped_seed_count,
        "max_accepted_per_seed": max_accepted_per_seed,
        "recipe_count": len(active_recipes),
        "attempted_recipe_count": len(records),
        "static_gate_counts": dict(Counter(item.static_gate_status for item in records)),
        "tier_counts": dict(Counter(item.rewrite_quality_tier for item in records)),
        "bucket_counts": dict(Counter(item.profile_bucket for item in accepted_records)),
        "accepted_by_bucket": dict(Counter(item.profile_bucket for item in accepted_records)),
        "strided_accepted_count": sum(1 for item in accepted_records if item.is_strided),
        "verification_stage_counts": dict(Counter(_verification_stage_from_record(item) for item in accepted_records)),
        "verification_result_counts": _verification_result_counts(accepted_records),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    summary.update(seed_progress)
    if extra_summary:
        summary.update(extra_summary)
    write_json_atomic(teacher_summary_path(config, run_id), summary)
    return summary


class TeacherCheckpointState:
    def __init__(
        self,
        config: ProjectConfig,
        run_id: str,
        *,
        records_by_key: dict[str, TeacherRewriteRecord],
        seed_sample_ids: Sequence[str],
        seed_count: int,
        skipped_seed_count: int,
        max_accepted_per_seed: int,
        active_recipes: Sequence[str],
        restored_record_count: int,
        extra_summary: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id
        self.records_by_key = records_by_key
        self.seed_sample_ids = tuple(seed_sample_ids)
        self.seed_count = seed_count
        self.skipped_seed_count = skipped_seed_count
        self.max_accepted_per_seed = max_accepted_per_seed
        self.active_recipes = tuple(active_recipes)
        self.restored_record_count = restored_record_count
        self.extra_summary = _restore_dispatch_summary_fields(config, run_id)
        self.extra_summary["inflight_request_count"] = 0
        self.extra_summary.update(extra_summary or {})
        self.extra_summary.setdefault("aborted", False)
        self.extra_summary.setdefault("abort_reason", "")
        self.extra_summary.setdefault("abort_error_excerpt", "")
        self.extra_summary.setdefault("aborted_at_dispatch_count", 0)
        self.extra_summary.setdefault("min_dispatch_delta_s", 0.0)
        self.extra_summary.setdefault("dispatch_gap_violation_count", 0)
        limit = self.extra_summary.get("max_total_dispatches")
        if limit not in (None, 0):
            self.extra_summary["dispatch_budget_remaining"] = max(
                0,
                int(limit) - int(self.extra_summary.get("dispatch_count", 0)),
            )
        self.lock = threading.Lock()
        self._last_dispatch_monotonic_s: float | None = None
        self.journal_updates_since_compact = 0
        if teacher_journal_path(config, run_id).exists():
            _compact_teacher_records(config, run_id, records_by_key)
        self._write_summary_locked()

    def _write_summary_locked(self) -> dict[str, Any]:
        return _write_summary(
            self.config,
            self.run_id,
            self.records_by_key,
            seed_sample_ids=self.seed_sample_ids,
            seed_count=self.seed_count,
            skipped_seed_count=self.skipped_seed_count,
            max_accepted_per_seed=self.max_accepted_per_seed,
            active_recipes=self.active_recipes,
            restored_record_count=self.restored_record_count,
            extra_summary=self.extra_summary,
        )

    def snapshot_seed_records(self, sample_id: str) -> list[TeacherRewriteRecord]:
        with self.lock:
            return [
                record
                for record in self.records_by_key.values()
                if record.sample_id == sample_id
            ]

    def update_summary(self, **kwargs: Any) -> dict[str, Any]:
        with self.lock:
            if "skipped_seed_count" in kwargs:
                self.skipped_seed_count = int(kwargs["skipped_seed_count"])
                kwargs = {key: value for key, value in kwargs.items() if key != "skipped_seed_count"}
            self.extra_summary.update(kwargs)
            return self._write_summary_locked()

    def dispatch_limit_reached(self) -> bool:
        with self.lock:
            limit = self.extra_summary.get("max_total_dispatches")
            if limit in (None, 0):
                return False
            return int(self.extra_summary.get("dispatch_count", 0)) >= int(limit)

    def abort_requested(self) -> bool:
        with self.lock:
            return bool(self.extra_summary.get("aborted", False))

    def should_stop_dispatching(self) -> bool:
        with self.lock:
            if bool(self.extra_summary.get("aborted", False)):
                return True
            limit = self.extra_summary.get("max_total_dispatches")
            if limit in (None, 0):
                return False
            return int(self.extra_summary.get("dispatch_count", 0)) >= int(limit)

    def abort(self, *, reason: str, error_excerpt: str = "") -> dict[str, Any]:
        with self.lock:
            self.extra_summary["aborted"] = True
            self.extra_summary["abort_reason"] = str(reason or "")
            self.extra_summary["abort_error_excerpt"] = str(error_excerpt or "")[:500]
            self.extra_summary["aborted_at_dispatch_count"] = int(
                self.extra_summary.get("dispatch_count", 0) or 0
            )
            return self._write_summary_locked()

    def record_dispatch(
        self,
        *,
        sample_id: str,
        recipe_id: str,
        prompt_length: int,
        dispatched_at: str,
        dispatch_monotonic_s: float,
        dispatch_elapsed_s: float,
    ) -> bool:
        with self.lock:
            limit = self.extra_summary.get("max_total_dispatches")
            if limit not in (None, 0) and int(self.extra_summary.get("dispatch_count", 0)) >= int(limit):
                return False
            dispatch_count = int(self.extra_summary.get("dispatch_count", 0)) + 1
            self.extra_summary["dispatch_count"] = dispatch_count
            self.extra_summary.setdefault("dispatch_first_at", dispatched_at)
            self.extra_summary["dispatch_last_at"] = dispatched_at
            dispatch_window_s = _dispatch_window_seconds(
                str(self.extra_summary.get("dispatch_first_at", "") or ""),
                dispatched_at,
            )
            if dispatch_window_s is not None:
                self.extra_summary["dispatch_window_s"] = dispatch_window_s
            dispatch_delta_s = None
            if self._last_dispatch_monotonic_s is not None:
                dispatch_delta_s = round(
                    max(0.0, dispatch_monotonic_s - self._last_dispatch_monotonic_s),
                    6,
                )
            self._last_dispatch_monotonic_s = dispatch_monotonic_s
            if dispatch_delta_s is not None:
                prior_min = float(self.extra_summary.get("min_dispatch_delta_s", 0.0) or 0.0)
                if prior_min <= 0.0 or dispatch_delta_s < prior_min:
                    self.extra_summary["min_dispatch_delta_s"] = dispatch_delta_s
                expected_interval = float(self.extra_summary.get("dispatch_interval_s", 0.0) or 0.0)
                if (
                    expected_interval > 0.0
                    and dispatch_delta_s + TEACHER_DISPATCH_JITTER_TOLERANCE_S < expected_interval
                ):
                    self.extra_summary["dispatch_gap_violation_count"] = (
                        int(self.extra_summary.get("dispatch_gap_violation_count", 0)) + 1
                    )
            inflight = int(self.extra_summary.get("inflight_request_count", 0)) + 1
            self.extra_summary["inflight_request_count"] = inflight
            self.extra_summary["peak_inflight_request_count"] = max(
                int(self.extra_summary.get("peak_inflight_request_count", 0)),
                inflight,
            )
            if limit not in (None, 0):
                self.extra_summary["dispatch_budget_remaining"] = max(0, int(limit) - dispatch_count)
            _append_teacher_dispatch_log(
                self.config,
                self.run_id,
                [
                    {
                        "dispatch_index": dispatch_count,
                        "dispatched_at": dispatched_at,
                        "dispatch_elapsed_s": dispatch_elapsed_s,
                        "sample_id": sample_id,
                        "recipe_id": recipe_id,
                        "prompt_length": prompt_length,
                    }
                ],
            )
            return True

    def record_dispatch_completion(self) -> None:
        with self.lock:
            inflight = max(0, int(self.extra_summary.get("inflight_request_count", 0)) - 1)
            self.extra_summary["inflight_request_count"] = inflight

    def commit_records(self, records: Sequence[TeacherRewriteRecord]) -> dict[str, Any]:
        if not records:
            with self.lock:
                return self._write_summary_locked()
        with self.lock:
            for record in records:
                self.records_by_key[_teacher_record_key(record.sample_id, record.recipe_id)] = record
            _append_teacher_journal(self.config, self.run_id, records)
            self.journal_updates_since_compact += len(records)
            if self.journal_updates_since_compact >= TEACHER_JOURNAL_COMPACT_INTERVAL:
                _compact_teacher_records(self.config, self.run_id, self.records_by_key)
                self.journal_updates_since_compact = 0
            return self._write_summary_locked()

    def finalize(self, **kwargs: Any) -> dict[str, Any]:
        with self.lock:
            if "skipped_seed_count" in kwargs:
                self.skipped_seed_count = int(kwargs["skipped_seed_count"])
                kwargs = {key: value for key, value in kwargs.items() if key != "skipped_seed_count"}
            self.extra_summary.update(kwargs)
            self.extra_summary["inflight_request_count"] = 0
            _compact_teacher_records(self.config, self.run_id, self.records_by_key)
            self.journal_updates_since_compact = 0
            return self._write_summary_locked()


def _dedupe_triplet(code: str) -> tuple[str, tuple[str, ...], str]:
    normalized = normalize_code(code)
    symbols = tuple(sorted(dict.fromkeys(extract_rvv_symbols(code))))
    fingerprint = structural_fingerprint(code)
    return fingerprint, symbols, normalized


def _candidate_record_from_teacher(record: TeacherRewriteRecord, *, benchmark_enabled: bool) -> CandidateRecord:
    validation = dict(record.validation)
    if not benchmark_enabled:
        validation["benchmark_command_template"] = ""
    return CandidateRecord(
        sample_id=record.sample_id,
        family=record.family,
        domain=record.domain,
        source_origin=record.source_origin,
        split=record.split,
        system=record.system,
        tags=list(record.tags),
        headers=list(record.headers),
        seed_code=record.seed_code,
        prompt=record.prompt,
        validation=validation,
        candidate_pool=[],
    )


def _teacher_seed_from_record(record: TeacherRewriteRecord) -> SeedRecord:
    return SeedRecord(
        sample_id=record.sample_id,
        seed_code=record.seed_code,
        family=record.family,
        domain=record.domain,
        source_origin=record.source_origin,
        headers=list(record.headers),
        system=record.system,
        tags=list(record.tags),
        validation=dict(record.validation),
        split=record.split,
    )


def _teacher_prompt_profile(record: TeacherRewriteRecord) -> str:
    prompt_profile = str(record.metadata.get("prompt_profile", "") or "").strip()
    if prompt_profile:
        return prompt_profile
    return "stride_or_mixed_mutation" if record.is_strided else record.profile_bucket


def _teacher_intrinsic_whitelist(record: TeacherRewriteRecord, seed: SeedRecord) -> list[str]:
    whitelist = [
        str(item).strip()
        for item in list(record.metadata.get("prompt_intrinsic_whitelist", []) or [])
        if str(item).strip()
    ]
    if whitelist:
        return whitelist
    return list(prompt_profile_intrinsic_whitelist(seed, _teacher_prompt_profile(record)))


def _teacher_grounding_block(
    config: ProjectConfig,
    seed: SeedRecord,
    prompt_profile: str,
    intrinsic_whitelist: list[str],
    kb: dict[str, object] | None,
) -> str:
    if config.grounding is None or kb is None:
        return ""
    grounding_payload = select_seed_grounding(
        seed,
        prompt_profile=prompt_profile,
        kb=kb,
        max_prototypes=config.grounding.max_prototypes_per_prompt,
        max_examples=config.grounding.max_examples_per_prompt,
        intrinsic_whitelist=intrinsic_whitelist,
    )
    return render_grounding_block(grounding_payload)


def _record_verification_failure(
    record: TeacherRewriteRecord,
    *,
    stage: str,
    verification: VerificationResult,
    repair_attempt: int,
) -> None:
    failures = list(record.metadata.get("verification_failures", []) or [])
    excerpt_limit = max(200, int(record.metadata.get("verification_error_chars", 3000) or 3000))
    message = (
        verification.stdout
        or verification.stderr
        or str(verification.metadata.get("compile_failure_reason", "") or "")
        or verification.classification
    )
    failures.append(
        {
            "stage": stage,
            "repair_attempt": repair_attempt,
            "classification": verification.classification,
            "failure_reason": str(
                verification.metadata.get("compile_failure_reason", "") or verification.classification
            ),
            "compile_pass": verification.compile_pass,
            "test_pass": verification.test_pass,
            "benchmark_pass": verification.benchmark_pass,
            "stdout_excerpt": _compile_feedback_error_excerpt(verification.stdout or "", excerpt_limit),
            "stderr_excerpt": _compile_feedback_error_excerpt(verification.stderr or "", excerpt_limit),
            "diagnostic_excerpt": _compile_feedback_error_excerpt(message, excerpt_limit),
            "compile_command_template": str(
                verification.metadata.get("compile_command_template", "") or ""
            ),
            "test_command_template": str(
                verification.metadata.get("test_command_template", "") or ""
            ),
            "benchmark_command_template": str(
                verification.metadata.get("benchmark_command_template", "") or ""
            ),
        }
    )
    record.metadata["verification_failures"] = failures


def _record_repair_attempt(
    record: TeacherRewriteRecord,
    *,
    attempt: int,
    status: str,
    failure_stage: str,
    failure_reason: str,
    provider: str,
    model: str,
    prompt_length: int,
    verification: VerificationResult | None = None,
) -> None:
    repairs = list(record.metadata.get("verification_repairs", []) or [])
    entry: dict[str, Any] = {
        "attempt": attempt,
        "status": status,
        "failure_stage": failure_stage,
        "failure_reason": failure_reason,
        "provider": provider,
        "model": model,
        "prompt_length": prompt_length,
    }
    if verification is not None:
        entry["compile_pass"] = verification.compile_pass
        entry["test_pass"] = verification.test_pass
        entry["benchmark_pass"] = verification.benchmark_pass
        entry["classification"] = verification.classification
    repairs.append(entry)
    record.metadata["verification_repairs"] = repairs


def _teacher_failure_feedback(
    verification: VerificationResult,
    *,
    stage: str,
    error_chars: int,
) -> tuple[str, str, str]:
    if stage == "compile_only" or verification.compile_pass is False:
        failure_stage = "compile_fail"
        failure_reason = str(
            verification.metadata.get("compile_failure_reason", "") or verification.classification
        )
    else:
        failure_stage = "semantic_bug"
        failure_reason = "semantic_bug"
    message = (
        verification.stdout
        or verification.stderr
        or str(verification.metadata.get("compile_failure_reason", "") or "")
        or verification.classification
    )
    excerpt = _compile_feedback_error_excerpt(message, error_chars)
    return failure_stage, failure_reason, excerpt


def _teacher_retry_invalid_symbols(
    record: TeacherRewriteRecord,
    *,
    compile_feedback: str,
    intrinsic_whitelist: list[str],
) -> list[str]:
    known_invalid = [str(item).strip() for item in record.unknown_rvv_symbols if str(item).strip()]
    if known_invalid:
        return list(dict.fromkeys(known_invalid))
    candidate_symbols = set(extract_rvv_symbols(record.response or ""))
    feedback_symbols = set(extract_rvv_symbols(compile_feedback or ""))
    invalid = [
        symbol
        for symbol in sorted(candidate_symbols | feedback_symbols)
        if symbol and symbol not in intrinsic_whitelist
    ]
    return invalid


def _teacher_repair_prompt(
    record: TeacherRewriteRecord,
    *,
    seed: SeedRecord,
    grounding_block: str,
    prompt_profile: str,
    intrinsic_whitelist: list[str],
    previous_candidate: str,
    compile_feedback: str,
    retry_index: int,
    failure_stage: str,
    failure_reason: str,
    invalid_symbols: list[str],
) -> str:
    bucket, is_strided = teacher_profile_bucket(seed)
    return (
        render_compile_feedback_prompt(
            seed=seed,
            previous_candidate=previous_candidate,
            compile_feedback=compile_feedback,
            retry_index=retry_index,
            failure_stage=failure_stage,
            failure_reason=failure_reason,
            grounding_block=grounding_block,
            prompt_profile=prompt_profile,
            intrinsic_whitelist=intrinsic_whitelist,
            invalid_symbols=invalid_symbols,
        )
        + "\n"
        + _teacher_hard_constraint_block()
        + _recipe_suffix(record.recipe_id, seed, bucket, is_strided)
    )


def _maybe_repair_teacher_verification_failure(
    config: ProjectConfig,
    *,
    record: TeacherRewriteRecord,
    stage: str,
    verification: VerificationResult,
    repair_attempts: int,
    runner,
    provider: CodexProvider | None,
    kb: dict[str, object] | None,
) -> TeacherRewriteRecord:
    if repair_attempts <= 0:
        return record
    if stage == "benchmark_audit":
        return record
    if stage == "compile_only":
        should_repair = not verification.compile_pass
    else:
        should_repair = verification.compile_pass is False or verification.test_pass is False
    if not should_repair:
        return record

    seed = _teacher_seed_from_record(record)
    prompt_profile = _teacher_prompt_profile(record)
    intrinsic_whitelist = _teacher_intrinsic_whitelist(record, seed)
    grounding_block = _teacher_grounding_block(config, seed, prompt_profile, intrinsic_whitelist, kb)
    error_chars = max(200, int(config.codex.compile_feedback_error_chars))
    record.metadata["verification_error_chars"] = error_chars
    active_candidate = record.response
    last_verification = verification

    for attempt in range(1, repair_attempts + 1):
        failure_stage, failure_reason, compile_feedback = _teacher_failure_feedback(
            last_verification,
            stage=stage,
            error_chars=error_chars,
        )
        invalid_symbols = _teacher_retry_invalid_symbols(
            record,
            compile_feedback=compile_feedback,
            intrinsic_whitelist=intrinsic_whitelist,
        )
        prompt = _teacher_repair_prompt(
            record,
            seed=seed,
            grounding_block=grounding_block,
            prompt_profile=prompt_profile,
            intrinsic_whitelist=intrinsic_whitelist,
            previous_candidate=active_candidate,
            compile_feedback=compile_feedback,
            retry_index=attempt,
            failure_stage=failure_stage,
            failure_reason=failure_reason,
            invalid_symbols=invalid_symbols,
        )
        if provider is None:
            break
        result = provider.generate(prompt)
        if result.status != "ok":
            _record_repair_attempt(
                record,
                attempt=attempt,
                status="provider_error",
                failure_stage=failure_stage,
                failure_reason=result.error or "provider_error",
                provider=result.provider,
                model=result.model,
                prompt_length=len(prompt),
            )
            continue
        if config.grounding is None or kb is None:
            sanitized = result.content
            gate_stage = "ready_for_verification"
            gate_reason = ""
            gate_metadata: dict[str, object] = {}
        else:
            gate_stage, gate_reason, sanitized, gate_metadata = _evaluate_candidate_text(
                seed,
                result.content,
                prompt_profile,
                config=config,
                kb=kb,
            )
        if gate_stage != "ready_for_verification":
            _record_repair_attempt(
                record,
                attempt=attempt,
                status="static_gate_failed",
                failure_stage=gate_stage,
                failure_reason=gate_reason,
                provider=result.provider,
                model=result.model,
                prompt_length=len(prompt),
            )
            active_candidate = sanitized or result.content or active_candidate
            last_verification = VerificationResult(
                provider=result.provider,
                model=result.model,
                status="invalid",
                compile_pass=False,
                test_pass=None,
                benchmark_pass=None,
                classification=gate_stage,
                stdout=gate_reason,
                stderr="",
                metadata={"compile_failure_reason": gate_reason},
            )
            continue
        active_candidate = sanitized
        repaired_compile = compile_check_candidate(
            config,
            runner,
            _candidate_record_from_teacher(record, benchmark_enabled=False),
            result.provider,
            result.model,
            sanitized,
            f"{record.recipe_id}_repair_{attempt}_compile_only",
        )
        if not repaired_compile.compile_pass:
            _record_verification_failure(
                record,
                stage="compile_only",
                verification=repaired_compile,
                repair_attempt=attempt,
            )
            _record_repair_attempt(
                record,
                attempt=attempt,
                status="compile_error",
                failure_stage="compile_fail",
                failure_reason=str(
                    repaired_compile.metadata.get("compile_failure_reason", "")
                    or repaired_compile.classification
                ),
                provider=result.provider,
                model=result.model,
                prompt_length=len(prompt),
                verification=repaired_compile,
            )
            last_verification = repaired_compile
            continue

        repaired_differential: VerificationResult | None = None
        if stage == "differential":
            repaired_differential = _verify_candidate(
                config,
                runner,
                _candidate_record_from_teacher(record, benchmark_enabled=False),
                result.provider,
                result.model,
                sanitized,
                f"{record.recipe_id}_repair_{attempt}_differential",
            )
            if repaired_differential.compile_pass is False or repaired_differential.test_pass is False:
                _record_verification_failure(
                    record,
                    stage="differential",
                    verification=repaired_differential,
                    repair_attempt=attempt,
                )
                _record_repair_attempt(
                    record,
                    attempt=attempt,
                    status="compile_error" if repaired_differential.compile_pass is False else "semantic_bug",
                    failure_stage="compile_fail" if repaired_differential.compile_pass is False else "semantic_bug",
                    failure_reason=(
                        str(
                            repaired_differential.metadata.get("compile_failure_reason", "")
                            or repaired_differential.classification
                        )
                        if repaired_differential.compile_pass is False
                        else "semantic_bug"
                    ),
                    provider=result.provider,
                    model=result.model,
                    prompt_length=len(prompt),
                    verification=repaired_differential,
                )
                last_verification = repaired_differential
                continue

        record.response = sanitized
        record.provider = result.provider
        record.model = result.model
        record.structural_fingerprint = structural_fingerprint(sanitized)
        record.rvv_symbols = [str(item) for item in list(gate_metadata.get("rvv_symbols", []) or [])]
        record.unknown_rvv_symbols = [
            str(item) for item in list(gate_metadata.get("unknown_rvv_symbols", []) or []) if str(item).strip()
        ]
        record.metadata.update(gate_metadata)
        record.compile_verification = repaired_compile
        if repaired_differential is not None:
            record.differential_verification = repaired_differential
            record.benchmark_audit_verification = None
        else:
            record.differential_verification = None
            record.benchmark_audit_verification = None
        _record_repair_attempt(
            record,
            attempt=attempt,
            status="success",
            failure_stage="",
            failure_reason="",
            provider=result.provider,
            model=result.model,
            prompt_length=len(prompt),
            verification=repaired_differential or repaired_compile,
        )
        return record

    if stage == "compile_only":
        record.compile_verification = last_verification
    elif stage == "differential":
        record.differential_verification = last_verification
    return record


def _verification_stage_from_record(record: TeacherRewriteRecord) -> str:
    if record.benchmark_audit_verification is not None:
        if record.benchmark_audit_verification.benchmark_pass:
            return "benchmark_audit"
        return "benchmark_failed"
    if record.differential_verification is not None:
        differential_pass = (
            record.differential_verification.compile_pass is not False
            and record.differential_verification.test_pass is not False
        )
        return "differential" if differential_pass else "differential_failed"
    if record.compile_verification is not None:
        return "compile_only" if record.compile_verification.compile_pass else "compile_failed"
    return "pending"


def _update_record_tier(record: TeacherRewriteRecord) -> None:
    if record.benchmark_audit_verification is not None and record.benchmark_audit_verification.benchmark_pass:
        record.rewrite_quality_tier = "gold"
    elif record.differential_verification is not None and record.differential_verification.test_pass is not False:
        record.rewrite_quality_tier = "silver"
    else:
        record.rewrite_quality_tier = "pending"


def generate_rvv_sft_rewrites(
    config: ProjectConfig,
    *,
    run_id: str | None = None,
    sample_ids: set[str] | None = None,
    limit: int | None = None,
    request_rate_per_second: float = TEACHER_DEFAULT_REQUESTS_PER_SECOND,
    parallel_workers: int | None = None,
    max_accepted_per_seed: int = TEACHER_MAX_ACCEPTED_PER_SEED,
    max_recipe_count: int | None = TEACHER_DEFAULT_MAX_RECIPE_COUNT,
    max_active_requests: int | None = None,
    max_inflight_window: int | None = None,
    max_total_dispatches: int | None = None,
    abort_on_rate_limit: bool = False,
    retry_failed_seeds: bool = False,
    retry_failure_statuses: Sequence[str] | None = None,
    force: bool = False,
    codex_provider: CodexProvider | None = None,
) -> dict[str, Any]:
    active_run_id = run_id or _default_run_id()
    output_dir = teacher_run_dir(config, active_run_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = load_curated_seeds(config)
    if sample_ids is not None:
        seeds = [seed for seed in seeds if seed.sample_id in sample_ids]
    if limit is not None:
        seeds = seeds[:limit]
    seeds = sorted(seeds, key=lambda item: item.sample_id)

    provider = codex_provider or CodexProvider(config.codex)
    kb = load_rvv_api_kb(config)
    request_rate_per_second = max(0.1, float(request_rate_per_second))
    if max_recipe_count is not None and max_recipe_count <= 0:
        max_recipe_count = None
    selected_recipe_ids = active_recipe_ids(max_recipe_count)
    if max_active_requests is not None and max_active_requests <= 0:
        max_active_requests = None
    if max_inflight_window is not None and max_inflight_window <= 0:
        max_inflight_window = None
    resolved_max_active_requests = (
        max_active_requests
        if max_active_requests is not None
        else max_inflight_window
    )
    if resolved_max_active_requests is None:
        resolved_max_active_requests = TEACHER_DEFAULT_MAX_ACTIVE_REQUESTS
    if max_total_dispatches is not None and max_total_dispatches <= 0:
        max_total_dispatches = None
    resolved_retry_failure_statuses = (
        _normalize_teacher_retry_failure_statuses(retry_failure_statuses)
        if retry_failed_seeds
        else ()
    )
    records_by_key = {
        _teacher_record_key(item.sample_id, item.recipe_id): item
        for item in load_teacher_rewrite_records(config, active_run_id)
    }
    restored_record_count = len(records_by_key)
    skipped_seed_count = 0
    seed_sample_ids = [seed.sample_id for seed in seeds]

    def generate_once(prompt: str):
        if isinstance(provider, CodexProvider):
            return provider.generate(
                prompt,
                max_retries=1,
                abort_on_rate_limit=abort_on_rate_limit,
            )
        return provider.generate(prompt)

    def stop_requested() -> bool:
        if checkpoint_state.should_stop_dispatching():
            return True
        if isinstance(provider, CodexProvider) and provider.abort_requested():
            return True
        return False

    request_scheduler = StrictCadenceRequestScheduler(
        request_rate_per_second,
        max_active_requests=resolved_max_active_requests,
    )

    def run_seed(seed: SeedRecord) -> list[TeacherRewriteRecord]:
        bucket, is_strided = teacher_profile_bucket(seed)
        prompt_profile = "stride_or_mixed_mutation" if is_strided else bucket
        intrinsic_whitelist = list(prompt_profile_intrinsic_whitelist(seed, prompt_profile))
        grounding_payload = select_seed_grounding(
            seed,
            prompt_profile=prompt_profile,
            kb=kb,
            max_prototypes=config.grounding.max_prototypes_per_prompt,
            max_examples=config.grounding.max_examples_per_prompt,
            intrinsic_whitelist=intrinsic_whitelist,
        )
        grounding_block = render_grounding_block(grounding_payload)

        existing_by_recipe = {
            record.recipe_id: record
            for record in checkpoint_state.snapshot_seed_records(seed.sample_id)
        }
        retryable_recipe_ids = set(retry_recipe_ids_by_sample_id.get(seed.sample_id, ()))
        if retryable_recipe_ids:
            existing_by_recipe = {
                recipe_id: record
                for recipe_id, record in existing_by_recipe.items()
                if recipe_id not in retryable_recipe_ids
            }
        prior_attempts = [
            existing_by_recipe[recipe_id]
            for recipe_id in selected_recipe_ids
            if recipe_id in existing_by_recipe
        ]
        seen_dedup_keys = {
            _dedupe_triplet(record.response)
            for record in prior_attempts
            if record.static_gate_status == "accepted"
        }
        accepted_count = sum(1 for record in prior_attempts if record.static_gate_status == "accepted")
        produced: list[TeacherRewriteRecord] = []
        for recipe_id in selected_recipe_ids:
            existing = existing_by_recipe.get(recipe_id)
            if existing is not None and not force:
                produced.append(existing)
                continue
            if accepted_count >= max_accepted_per_seed:
                break
            if stop_requested():
                break
            prompt = render_teacher_recipe_prompt(
                seed,
                recipe_id=recipe_id,
                grounding_block=grounding_block,
                prompt_profile=prompt_profile,
                intrinsic_whitelist=intrinsic_whitelist,
                prior_attempts=prior_attempts,
            )
            if not request_scheduler.acquire(
                sample_id=seed.sample_id,
                recipe_id=recipe_id,
                prompt_length=len(prompt),
                dispatch_callback=checkpoint_state.record_dispatch,
                cancel_check=stop_requested,
            ):
                break
            try:
                result = generate_once(prompt)
            finally:
                request_scheduler.release()
                checkpoint_state.record_dispatch_completion()
            stage = "provider_error"
            reason = result.error or ""
            sanitized = result.content
            rvv_symbols: list[str] = []
            unknown_symbols: list[str] = []
            fingerprint = structural_fingerprint(sanitized or result.content)
            if result.status == "ok":
                stage, reason, sanitized, metadata = _evaluate_candidate_text(
                    seed,
                    result.content,
                    prompt_profile,
                    config=config,
                    kb=kb,
                )
                rvv_symbols = list(metadata.get("rvv_symbols", []))
                unknown_symbols = list(metadata.get("unknown_rvv_symbols", []))
                fingerprint = structural_fingerprint(sanitized)
            status = stage
            if result.status != "ok":
                status = "provider_error"
            elif stage == "ready_for_verification":
                dedupe_key = _dedupe_triplet(sanitized)
                if dedupe_key in seen_dedup_keys:
                    status = "duplicate"
                    reason = "duplicate_rewrite"
                else:
                    status = "accepted"
                    seen_dedup_keys.add(dedupe_key)
                    accepted_count += 1
            record = TeacherRewriteRecord(
                sample_id=seed.sample_id,
                split=seed.split,
                family=seed.family,
                domain=seed.domain,
                source_origin=seed.source_origin,
                system=seed.system,
                tags=list(seed.tags),
                seed_code=seed.seed_code,
                headers=list(seed.headers),
                validation=dict(seed.validation),
                profile_bucket=bucket,
                is_strided=is_strided,
                recipe_id=recipe_id,
                prompt=prompt,
                response=sanitized,
                provider=result.provider,
                model=result.model,
                structural_fingerprint=fingerprint,
                rvv_symbols=rvv_symbols,
                unknown_rvv_symbols=unknown_symbols,
                static_gate_status=status,
                static_gate_reason=reason,
                metadata={
                    "grounding_kb_source": grounding_payload.get("kb_source", ""),
                    "grounding_kb_version": grounding_payload.get("kb_version", ""),
                    "prompt_profile": prompt_profile,
                    "prompt_intrinsic_whitelist": intrinsic_whitelist,
                },
            )
            prior_attempts.append(record)
            existing_by_recipe[recipe_id] = record
            produced.append(record)
            checkpoint_state.commit_records([record])
            if abort_on_rate_limit and _generation_result_is_rate_limited(result):
                checkpoint_state.abort(
                    reason="rate_limited",
                    error_excerpt=result.error or "rate_limited",
                )
                break
        return produced

    checkpoint_state = TeacherCheckpointState(
        config,
        active_run_id,
        records_by_key=records_by_key,
        seed_sample_ids=seed_sample_ids,
        seed_count=len(seeds),
        skipped_seed_count=skipped_seed_count,
        max_accepted_per_seed=max_accepted_per_seed,
        active_recipes=selected_recipe_ids,
        restored_record_count=restored_record_count,
        extra_summary={
            "request_rate_per_second": request_rate_per_second,
            "dispatch_interval_s": round(1.0 / request_rate_per_second, 6),
            "max_recipe_count": len(selected_recipe_ids),
            "max_active_requests": resolved_max_active_requests or 0,
            "max_total_dispatches": max_total_dispatches or 0,
            "dispatch_budget_remaining": max_total_dispatches or 0,
            "abort_on_rate_limit": abort_on_rate_limit,
            "aborted": False,
            "abort_reason": "",
            "abort_error_excerpt": "",
            "aborted_at_dispatch_count": 0,
            "min_dispatch_delta_s": 0.0,
            "dispatch_gap_violation_count": 0,
            "retry_failed_seeds": retry_failed_seeds,
            "retry_failure_statuses": list(resolved_retry_failure_statuses),
        },
    )

    retry_recipe_ids_by_sample_id: dict[str, tuple[str, ...]] = {}
    if retry_failed_seeds and not force:
        for seed in seeds:
            retryable_recipe_ids = _teacher_retryable_recipe_ids(
                checkpoint_state.snapshot_seed_records(seed.sample_id),
                active_recipes=selected_recipe_ids,
                retry_failure_statuses=resolved_retry_failure_statuses,
            )
            if retryable_recipe_ids:
                retry_recipe_ids_by_sample_id[seed.sample_id] = retryable_recipe_ids

    def seed_done(seed: SeedRecord) -> bool:
        return _teacher_seed_done(
            checkpoint_state.snapshot_seed_records(seed.sample_id),
            max_accepted_per_seed=max_accepted_per_seed,
            active_recipes=selected_recipe_ids,
        )

    pending_seeds: list[SeedRecord] = []
    retry_failed_seed_count = 0
    retry_failed_recipe_count = 0
    for seed in seeds:
        retryable_recipe_ids = retry_recipe_ids_by_sample_id.get(seed.sample_id, ())
        if seed_done(seed) and not force and not retryable_recipe_ids:
            skipped_seed_count += 1
            continue
        if retryable_recipe_ids:
            retry_failed_seed_count += 1
            retry_failed_recipe_count += len(retryable_recipe_ids)
        pending_seeds.append(seed)
    worker_count = _automatic_teacher_worker_count(
        len(pending_seeds),
        request_rate_per_second=request_rate_per_second,
        timeout_s=config.codex.timeout_s,
        max_active_requests=resolved_max_active_requests,
    )
    checkpoint_state.update_summary(
        skipped_seed_count=skipped_seed_count,
        automatic_worker_count=worker_count,
        parallel_workers_deprecated=parallel_workers if parallel_workers is not None else 0,
        retry_failed_seed_count=retry_failed_seed_count,
        retry_failed_recipe_count=retry_failed_recipe_count,
    )
    try:
        if worker_count == 1:
            for seed in pending_seeds:
                run_seed(seed)
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(run_seed, seed) for seed in pending_seeds]
                for future in as_completed(futures):
                    future.result()
    except BaseException:
        checkpoint_state.finalize(skipped_seed_count=skipped_seed_count)
        raise
    return checkpoint_state.finalize(skipped_seed_count=skipped_seed_count)


def _audit_selection(records: Sequence[TeacherRewriteRecord]) -> list[TeacherRewriteRecord]:
    by_stratum: dict[tuple[str, str, bool], list[TeacherRewriteRecord]] = defaultdict(list)
    for record in records:
        if record.differential_verification is None or record.differential_verification.test_pass is False:
            continue
        by_stratum[(record.profile_bucket, record.recipe_id, record.is_strided)].append(record)
    selected: list[TeacherRewriteRecord] = []
    for key in sorted(by_stratum):
        items = sorted(
            by_stratum[key],
            key=lambda item: (item.sample_id, item.recipe_id),
        )
        sample_size = max(1, len(items) // 10)
        selected.extend(items[:sample_size])
    return selected


def verify_rvv_sft_rewrites(
    config: ProjectConfig,
    *,
    run_id: str,
    stage: str,
    sample_ids: set[str] | None = None,
    limit: int | None = None,
    parallel_workers: int | None = None,
    force: bool = False,
    runner=None,
    runner_factory=None,
    repair_mode: str = "verify_only",
    repair_attempts: int = 0,
    codex_provider: CodexProvider | None = None,
    record_prepare: Callable[[TeacherRewriteRecord], TeacherRewriteRecord] | None = None,
) -> dict[str, Any]:
    if stage not in {"compile_only", "differential", "benchmark_audit"}:
        raise ValueError(f"unsupported teacher rewrite verification stage: {stage}")
    records = load_teacher_rewrite_records(config, run_id)
    records_by_key = {_teacher_record_key(item.sample_id, item.recipe_id): item for item in records}
    restored_record_count = len(records_by_key)
    seed_sample_ids = sorted({item.sample_id for item in records_by_key.values()})
    active_recipes = tuple(sorted({item.recipe_id for item in records_by_key.values()})) or recipe_ids()
    repair_mode, repair_attempts = resolve_teacher_verify_repair_policy(repair_mode, repair_attempts)
    checkpoint_state = TeacherCheckpointState(
        config,
        run_id,
        records_by_key=records_by_key,
        seed_sample_ids=seed_sample_ids,
        seed_count=len(seed_sample_ids),
        skipped_seed_count=0,
        max_accepted_per_seed=TEACHER_MAX_ACCEPTED_PER_SEED,
        active_recipes=active_recipes,
        restored_record_count=restored_record_count,
        extra_summary={
            "stage": stage,
            "repair_mode": repair_mode,
            "repair_attempts": repair_attempts,
        },
    )
    accepted_records = [item for item in records if item.static_gate_status == "accepted"]
    if sample_ids is not None:
        accepted_records = [item for item in accepted_records if item.sample_id in sample_ids]
    if stage == "compile_only":
        pending = [
            item
            for item in accepted_records
            if force
            or item.compile_verification is None
            or _should_retry_teacher_verification_record(
                item,
                stage=stage,
                repair_mode=repair_mode,
                repair_attempts=repair_attempts,
            )
        ]
    elif stage == "differential":
        pending = [
            item
            for item in accepted_records
            if item.compile_verification is not None
            and item.compile_verification.compile_pass
            and (
                force
                or item.differential_verification is None
                or _should_retry_teacher_verification_record(
                    item,
                    stage=stage,
                    repair_mode=repair_mode,
                    repair_attempts=repair_attempts,
                )
            )
        ]
    else:
        pending = [
            item
            for item in _audit_selection(accepted_records)
            if force or item.benchmark_audit_verification is None
        ]
    pending = sorted(pending, key=lambda item: (item.sample_id, item.recipe_id))
    if limit is not None:
        pending = pending[:limit]
    if not pending:
        return checkpoint_state.finalize(
            stage=stage,
            verified_count=0,
            pending_count=0,
        )

    worker_count = parallel_workers or TEACHER_VERIFY_DEFAULT_PARALLEL_WORKERS
    worker_count = max(1, min(worker_count, len(pending)))
    thread_local = threading.local()
    kb = load_rvv_api_kb(config) if repair_attempts > 0 and config.grounding is not None else None
    checkpoint_state.update_summary(
        parallel_workers=worker_count,
        repair_mode=repair_mode,
        repair_attempts=repair_attempts,
    )

    def get_runner():
        active_runner = getattr(thread_local, "runner", None)
        if active_runner is None:
            if runner_factory is not None:
                active_runner = runner_factory()
            elif runner is not None:
                active_runner = runner
            else:
                from rvv_sft.remote import create_remote_runner

                active_runner = create_remote_runner(config)
            thread_local.runner = active_runner
        return active_runner

    def get_provider():
        if repair_attempts <= 0:
            return None
        active_provider = getattr(thread_local, "provider", None)
        if active_provider is None:
            active_provider = codex_provider or CodexProvider(config.codex)
            thread_local.provider = active_provider
        return active_provider

    def verify_one(record: TeacherRewriteRecord) -> TeacherRewriteRecord:
        active_runner = get_runner()
        active_provider = get_provider()
        remaining_repair_attempts = _remaining_teacher_verification_repairs(
            record,
            repair_attempts=repair_attempts,
        )
        if record_prepare is not None:
            record = record_prepare(record)
        candidate_record = _candidate_record_from_teacher(
            record,
            benchmark_enabled=(stage == "benchmark_audit"),
        )
        if stage == "compile_only":
            verification = compile_check_candidate(
                config,
                active_runner,
                candidate_record,
                record.provider,
                record.model,
                record.response,
                f"{record.recipe_id}_compile_only",
            )
            if not verification.compile_pass:
                _record_verification_failure(
                    record,
                    stage="compile_only",
                    verification=verification,
                    repair_attempt=0,
                )
            record.compile_verification = verification
            record = _maybe_repair_teacher_verification_failure(
                config,
                record=record,
                stage=stage,
                verification=verification,
                repair_attempts=remaining_repair_attempts,
                runner=active_runner,
                provider=active_provider,
                kb=kb,
            )
        elif stage == "differential":
            verification = _verify_candidate(
                config,
                active_runner,
                candidate_record,
                record.provider,
                record.model,
                record.response,
                f"{record.recipe_id}_differential",
            )
            if verification.compile_pass is False or verification.test_pass is False:
                _record_verification_failure(
                    record,
                    stage="differential",
                    verification=verification,
                    repair_attempt=0,
                )
            record.differential_verification = verification
            record = _maybe_repair_teacher_verification_failure(
                config,
                record=record,
                stage=stage,
                verification=verification,
                repair_attempts=remaining_repair_attempts,
                runner=active_runner,
                provider=active_provider,
                kb=kb,
            )
        else:
            verification = _verify_candidate(
                config,
                active_runner,
                candidate_record,
                record.provider,
                record.model,
                record.response,
                f"{record.recipe_id}_benchmark_audit",
            )
            record.benchmark_audit_verification = verification
        _update_record_tier(record)
        return record

    try:
        if worker_count == 1:
            for record in pending:
                updated = verify_one(record)
                checkpoint_state.commit_records([updated])
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(verify_one, record) for record in pending]
                for future in as_completed(futures):
                    updated = future.result()
                    checkpoint_state.commit_records([updated])
    except BaseException:
        pending_count = len(
            [
                item
                for item in checkpoint_state.records_by_key.values()
                if item.static_gate_status == "accepted" and _verification_stage_from_record(item) == "pending"
            ]
        )
        checkpoint_state.finalize(
            stage=stage,
            verified_count=0,
            pending_count=pending_count,
        )
        raise
    pending_count = len(
        [
            item
            for item in checkpoint_state.records_by_key.values()
            if item.static_gate_status == "accepted" and _verification_stage_from_record(item) == "pending"
        ]
    )
    return checkpoint_state.finalize(
        stage=stage,
        verified_count=len(pending),
        pending_count=pending_count,
    )


def bronze_stratum_pass_rates(
    records: Sequence[TeacherRewriteRecord],
) -> dict[tuple[str, str, bool], float]:
    totals: Counter[tuple[str, str, bool]] = Counter()
    passes: Counter[tuple[str, str, bool]] = Counter()
    for record in records:
        key = (record.profile_bucket, record.recipe_id, record.is_strided)
        if record.differential_verification is None:
            continue
        totals[key] += 1
        if record.differential_verification.test_pass is not False:
            passes[key] += 1
    return {
        key: passes[key] / totals[key]
        for key in totals
        if totals[key] > 0
    }


def promote_teacher_record_tier(
    record: TeacherRewriteRecord,
    *,
    bronze_rates: dict[tuple[str, str, bool], float] | None = None,
) -> str:
    if record.benchmark_audit_verification is not None and record.benchmark_audit_verification.benchmark_pass:
        return "gold"
    if record.differential_verification is not None and record.differential_verification.test_pass is not False:
        return "silver"
    if record.compile_verification is not None and record.compile_verification.compile_pass:
        key = (record.profile_bucket, record.recipe_id, record.is_strided)
        if bronze_rates is not None and bronze_rates.get(key, 0.0) >= BRONZE_MIN_DIFFERENTIAL_RATE:
            return "bronze"
    return "pending"


def teacher_record_priority(record: TeacherRewriteRecord) -> tuple[int, int, int, str, str]:
    quality = promote_teacher_record_tier(record)
    verification_stage = _verification_stage_from_record(record)
    return (
        REWRITE_TIER_PRIORITY.get(quality, 9),
        0 if verification_stage == "benchmark_audit" else 1,
        RECIPE_IDS.index(record.recipe_id) if record.recipe_id in RECIPE_IDS else len(RECIPE_IDS),
        record.sample_id,
        record.recipe_id,
    )
