from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import threading

from rvv_sft.config import ProjectConfig
from rvv_sft.grounding import (
    load_rvv_api_kb,
    postprocess_candidate_output,
    render_grounding_block,
    select_seed_grounding,
)
from rvv_sft.io_utils import read_jsonl, write_jsonl_atomic
from rvv_sft.models import CandidateRecord, GenerationResult, VerifiedPairRecord
from rvv_sft.prompts import (
    chosen_prompt_profile,
    prompt_profile_intrinsic_whitelist,
    render_compile_feedback_prompt,
    render_prompt,
)
from rvv_sft.providers import build_rejected_provider
from rvv_sft.remote import create_remote_runner
from rvv_sft.seeds import load_curated_seeds
from rvv_sft.template_rewrites import build_template_candidate


READY_FOR_VERIFICATION_STAGE = "ready_for_verification"
RVV_SYMBOL_RE = re.compile(r"\b__riscv_[A-Za-z0-9_]+\b")


def _prompt_profile_override(metadata: dict[str, object] | None) -> str | None:
    if not metadata:
        return None
    prompt_profile = str(metadata.get("prompt_profile", "") or "").strip()
    if prompt_profile:
        return prompt_profile
    if bool(metadata.get("is_strided", False)):
        return "stride_or_mixed_mutation"
    profile_bucket = str(metadata.get("profile_bucket", "") or "").strip()
    if profile_bucket:
        return profile_bucket
    return None


def _persist_candidate_records(
    config: ProjectConfig,
    records_by_sample_id: dict[str, CandidateRecord],
) -> None:
    ordered = sorted(records_by_sample_id.values(), key=lambda item: item.sample_id)
    write_jsonl_atomic(config.paths.candidate_manifest, [item.to_dict() for item in ordered])


def _load_pair_records(path) -> dict[str, VerifiedPairRecord]:
    return {
        item["sample_id"]: VerifiedPairRecord.from_dict(item)
        for item in read_jsonl(path)
    }


def _persist_pair_records(path, records_by_sample_id: dict[str, VerifiedPairRecord]) -> None:
    ordered = sorted(records_by_sample_id.values(), key=lambda item: item.sample_id)
    write_jsonl_atomic(path, [item.to_dict() for item in ordered])


def _build_candidate_record(seed, prompt: str) -> CandidateRecord:
    return CandidateRecord(
        sample_id=seed.sample_id,
        family=seed.family,
        domain=seed.domain,
        source_origin=seed.source_origin,
        split=seed.split,
        system=seed.system,
        tags=list(seed.tags),
        headers=list(seed.headers),
        seed_code=seed.seed_code,
        prompt=prompt,
        validation=dict(seed.validation),
        candidate_pool=[],
    )


def _sync_record_from_seed(record: CandidateRecord, seed, prompt: str) -> CandidateRecord:
    record.family = seed.family
    record.domain = seed.domain
    record.source_origin = seed.source_origin
    record.split = seed.split
    record.system = seed.system
    record.tags = list(seed.tags)
    record.headers = list(seed.headers)
    record.seed_code = seed.seed_code
    record.prompt = prompt
    record.validation = dict(seed.validation)
    return record


def _normalized_type(value: str) -> str:
    return " ".join(value.split())


def _signature_matches(seed_code: str, candidate_code: str) -> tuple[bool, str]:
    from rvv_sft.validation_templates import parse_function_signature

    seed_signature = parse_function_signature(seed_code)
    candidate_signature = parse_function_signature(candidate_code)
    if seed_signature is None or candidate_signature is None:
        return False, "unable_to_parse_function_signature"
    if _normalized_type(seed_signature.return_type) != _normalized_type(candidate_signature.return_type):
        return (
            False,
            f"return_type_mismatch: expected {seed_signature.return_type}, got {candidate_signature.return_type}",
        )
    if seed_signature.function_name != candidate_signature.function_name:
        return (
            False,
            f"function_name_mismatch: expected {seed_signature.function_name}, got {candidate_signature.function_name}",
        )
    if len(seed_signature.arguments) != len(candidate_signature.arguments):
        return (
            False,
            f"argument_count_mismatch: expected {len(seed_signature.arguments)}, got {len(candidate_signature.arguments)}",
        )
    for index, (expected, actual) in enumerate(
        zip(seed_signature.arguments, candidate_signature.arguments, strict=True)
    ):
        if _normalized_type(expected.base_type) != _normalized_type(actual.base_type):
            return (
                False,
                f"argument_{index}_type_mismatch: expected {expected.base_type}, got {actual.base_type}",
            )
        if expected.is_pointer != actual.is_pointer:
            return (
                False,
                f"argument_{index}_pointer_mismatch: expected {expected.is_pointer}, got {actual.is_pointer}",
            )
        if expected.array_rank != actual.array_rank:
            return (
                False,
                f"argument_{index}_array_rank_mismatch: expected {expected.array_rank}, got {actual.array_rank}",
            )
    return True, ""


def _evaluate_candidate_text(
    seed,
    candidate_text: str,
    prompt_profile: str,
    *,
    config: ProjectConfig,
    kb: dict[str, object],
) -> tuple[str, str, str, dict[str, object]]:
    sanitized, metadata = postprocess_candidate_output(
        seed,
        candidate_text,
        kb=kb,
        enable_symbol_validation=config.grounding.enable_symbol_validation,
        enable_ast_autofix=config.grounding.enable_ast_autofix,
    )
    metadata.update(
        {
            "prompt_profile": prompt_profile,
            "signature_match": False,
            "symbol_validation_enabled": config.grounding.enable_symbol_validation,
            "ast_autofix_enabled": config.grounding.enable_ast_autofix,
            "symbol_validation_blocked": False,
        }
    )
    if not sanitized:
        return "no_output", "empty_response", sanitized, metadata
    if not metadata["function_extracted"]:
        return "non_function_output", "unable_to_extract_function", sanitized, metadata
    signature_match, signature_reason = _signature_matches(seed.seed_code, sanitized)
    metadata["signature_match"] = signature_match
    if not signature_match:
        return "signature_mismatch", signature_reason, sanitized, metadata
    if (
        metadata.get("unknown_rvv_symbols")
        and config.grounding.enable_symbol_validation
        and not config.candidate_pool.compile_gate_enabled
    ):
        metadata["symbol_validation_blocked"] = True
        return "compile_fail", "hallucinated_intrinsic", sanitized, metadata
    if not metadata["rvv_intrinsic_present"]:
        return "missing_rvv_intrinsic", "no __riscv_* intrinsic detected", sanitized, metadata
    return READY_FOR_VERIFICATION_STAGE, "", sanitized, metadata


def _normalize_generation_result(
    seed,
    result: GenerationResult,
    *,
    pool_index: int,
    endpoint_name: str,
    prompt_profile: str,
    config: ProjectConfig,
    kb: dict[str, object],
) -> GenerationResult:
    metadata = dict(result.metadata)
    metadata["prompt_profile"] = prompt_profile
    if result.status != "ok":
        stage = "no_output"
        reason = result.error or "provider_error"
        metadata.setdefault("failure_stage", stage)
        metadata.setdefault("failure_reason", reason)
        return GenerationResult(
            provider=result.provider,
            model=result.model,
            status=result.status,
            content=result.content,
            error=result.error,
            attempts=result.attempts,
            duration_s=result.duration_s,
            metadata=metadata,
            pool_index=pool_index,
            endpoint_name=endpoint_name,
            generation_stage=stage,
            failure_reason=reason,
            verification=None,
        )

    stage, reason, sanitized_content, gate_metadata = _evaluate_candidate_text(
        seed,
        result.content,
        prompt_profile,
        config=config,
        kb=kb,
    )
    metadata.update(gate_metadata)
    metadata["failure_stage"] = stage
    metadata["failure_reason"] = reason
    return GenerationResult(
        provider=result.provider,
        model=result.model,
        status=result.status,
        content=sanitized_content,
        error=result.error,
        attempts=result.attempts,
        duration_s=result.duration_s,
        metadata=metadata,
        pool_index=pool_index,
        endpoint_name=endpoint_name,
        generation_stage=stage,
        failure_reason=reason,
        verification=None,
    )


def _candidate_pool_complete(record: CandidateRecord | None, pool_size: int) -> bool:
    if record is None:
        return False
    present = {
        candidate.pool_index
        for candidate in record.candidate_pool
        if candidate.pool_index is not None
    }
    return len(present) >= pool_size and all(index in present for index in range(pool_size))


def _compile_feedback_error_excerpt(message: str, limit: int) -> str:
    text = " ".join(message.split())
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


def _candidate_compile_gate_passed(candidate: GenerationResult) -> bool:
    if candidate.status != "ok" or candidate.generation_stage != READY_FOR_VERIFICATION_STAGE:
        return False
    return bool(candidate.metadata.get("compile_feedback_passed", False))


def _candidate_is_template_compile_pass(candidate: GenerationResult) -> bool:
    if not _candidate_compile_gate_passed(candidate):
        return False
    return bool(candidate.metadata.get("template_rewrite_used"))


def _candidate_is_hard_negative(candidate: GenerationResult) -> bool:
    return candidate.status != "ok" or candidate.generation_stage != READY_FOR_VERIFICATION_STAGE


def _retry_invalid_symbols(
    candidate: GenerationResult,
    *,
    compile_feedback: str,
    intrinsic_whitelist: list[str],
) -> list[str]:
    known_invalid = [str(item) for item in candidate.metadata.get("unknown_rvv_symbols", []) if str(item).strip()]
    if known_invalid:
        return list(dict.fromkeys(known_invalid))
    candidate_symbols = set(RVV_SYMBOL_RE.findall(candidate.content or ""))
    feedback_symbols = set(RVV_SYMBOL_RE.findall(compile_feedback or ""))
    invalid = [
        symbol
        for symbol in sorted(candidate_symbols & feedback_symbols)
        if symbol not in intrinsic_whitelist
    ]
    return invalid


def _local_gate_retry_diagnostics(
    candidate: GenerationResult,
    *,
    error_chars: int,
) -> tuple[str, str, str] | None:
    if candidate.status != "ok":
        return None
    metadata = candidate.metadata
    unknown_symbols = [str(item) for item in metadata.get("unknown_rvv_symbols", []) if str(item).strip()]
    if unknown_symbols and metadata.get("symbol_validation_enabled", False):
        message = "unknown RVV symbols: " + ", ".join(unknown_symbols)
        return (
            "compile_fail",
            "hallucinated_intrinsic",
            _compile_feedback_error_excerpt(message, error_chars),
        )

    stage = str(candidate.generation_stage or "").strip()
    if stage not in {
        "no_output",
        "non_function_output",
        "signature_mismatch",
        "missing_rvv_intrinsic",
    }:
        return None

    reason = str(candidate.failure_reason or metadata.get("failure_reason", "")).strip() or stage
    diagnostics: list[str] = []
    if stage == "signature_mismatch":
        diagnostics.append("signature mismatch detected")
    diagnostics.append(reason)
    autofix_actions = [str(item) for item in metadata.get("autofix_actions", []) if str(item).strip()]
    if autofix_actions:
        diagnostics.append("autofix actions tried: " + ", ".join(autofix_actions))
    if stage == "non_function_output" and not metadata.get("function_extracted", True):
        diagnostics.append("no function body could be extracted from the response")
    if stage == "missing_rvv_intrinsic":
        diagnostics.append("response did not contain any __riscv_* intrinsic")
    if stage == "no_output":
        diagnostics.append("provider returned empty function output")
    message = " | ".join(item for item in diagnostics if item)
    return stage, reason, _compile_feedback_error_excerpt(message, error_chars)


def _candidate_pool_targets_met(
    candidates: list[GenerationResult],
    config: ProjectConfig,
) -> bool:
    min_compile_pass = max(0, config.candidate_pool.minimum_compile_pass_candidates)
    min_hard_negative = max(0, config.candidate_pool.minimum_hard_negative_candidates)
    if min_compile_pass == 0 and min_hard_negative == 0:
        return False
    compile_pass_count = sum(1 for candidate in candidates if _candidate_compile_gate_passed(candidate))
    hard_negative_count = sum(1 for candidate in candidates if _candidate_is_hard_negative(candidate))
    if (
        compile_pass_count >= min_compile_pass
        and hard_negative_count >= min_hard_negative
    ):
        return True
    if not config.candidate_pool.allow_template_single_compile_pass:
        return False
    template_compile_pass_count = sum(
        1 for candidate in candidates if _candidate_is_template_compile_pass(candidate)
    )
    return template_compile_pass_count >= 1 and hard_negative_count >= min_hard_negative


def _candidate_pool_generation_complete(
    record: CandidateRecord | None,
    *,
    base_pool_size: int,
    slot_limit: int,
    dynamic_pool_enabled: bool,
    config: ProjectConfig,
) -> bool:
    if record is None:
        return False
    if dynamic_pool_enabled and _candidate_pool_targets_met(record.candidate_pool, config):
        return True
    return _candidate_pool_complete(record, slot_limit if dynamic_pool_enabled else base_pool_size)


def _run_candidate_compile_gate(
    config: ProjectConfig,
    seed,
    prompt: str,
    grounding_block: str,
    prompt_profile: str,
    intrinsic_whitelist: list[str],
    kb: dict[str, object],
    provider,
    *,
    endpoint_name: str,
    pool_index: int,
    runner,
) -> GenerationResult:
    from rvv_sft.verification_pipeline import compile_check_candidate

    compile_feedback_retries = max(0, config.candidate_pool.compile_feedback_retries)
    compile_feedback_error_chars = max(200, config.candidate_pool.compile_feedback_error_chars)
    generation_call_count = 0
    compile_checks = 0
    retry_count = 0
    last_classification = ""
    last_reason = ""
    last_error_excerpt = ""
    active_prompt = prompt

    while True:
        result = provider.generate(active_prompt, system_prompt=seed.system)
        generation_call_count += 1
        normalized = _normalize_generation_result(
            seed,
            result,
            pool_index=pool_index,
            endpoint_name=endpoint_name,
            prompt_profile=prompt_profile,
            config=config,
            kb=kb,
        )
        normalized.metadata["generation_call_count"] = generation_call_count
        normalized.metadata["compile_feedback_retry_count"] = retry_count
        normalized.metadata["compile_feedback_compile_checks"] = compile_checks
        normalized.metadata["compile_feedback_passed"] = False
        normalized.metadata["compile_feedback_initial_compile_pass"] = False
        normalized.metadata["compile_feedback_recovered"] = False
        normalized.metadata["compile_feedback_retry_exhausted"] = False
        normalized.metadata["compile_feedback_last_classification"] = last_classification
        normalized.metadata["compile_feedback_last_reason"] = last_reason
        normalized.metadata["compile_feedback_last_error_excerpt"] = last_error_excerpt

        if not config.candidate_pool.compile_gate_enabled:
            return normalized
        local_gate_diagnostics = _local_gate_retry_diagnostics(
            normalized,
            error_chars=compile_feedback_error_chars,
        )
        if local_gate_diagnostics is not None:
            failure_stage, failure_reason, failure_excerpt = local_gate_diagnostics
            invalid_symbols = _retry_invalid_symbols(
                normalized,
                compile_feedback=failure_excerpt,
                intrinsic_whitelist=intrinsic_whitelist,
            )
            last_classification = f"local_gate:{failure_stage}"
            last_reason = failure_reason
            last_error_excerpt = failure_excerpt
            normalized.metadata["compile_feedback_last_classification"] = last_classification
            normalized.metadata["compile_feedback_last_reason"] = last_reason
            normalized.metadata["compile_feedback_last_error_excerpt"] = last_error_excerpt
            if retry_count >= compile_feedback_retries:
                normalized.metadata["compile_feedback_retry_exhausted"] = True
                normalized.metadata["failure_stage"] = failure_stage
                normalized.metadata["failure_reason"] = failure_reason
                normalized.failure_reason = failure_reason
                normalized.generation_stage = failure_stage
                return normalized
            retry_count += 1
            active_prompt = render_compile_feedback_prompt(
                seed=seed,
                previous_candidate=normalized.content,
                compile_feedback=failure_excerpt,
                retry_index=retry_count,
                failure_stage=failure_stage,
                failure_reason=failure_reason,
                grounding_block=grounding_block,
                prompt_profile=prompt_profile,
                intrinsic_whitelist=intrinsic_whitelist,
                invalid_symbols=invalid_symbols,
            )
            continue

        if normalized.status != "ok" or normalized.generation_stage != READY_FOR_VERIFICATION_STAGE:
            return normalized

        record = _build_candidate_record(seed, prompt)
        compile_verification = compile_check_candidate(
            config=config,
            runner=runner,
            record=record,
            provider_name=normalized.provider,
            model_name=normalized.model,
            candidate_code=normalized.content,
            kind=f"compile_gate_pool_{pool_index}",
        )
        compile_checks += 1
        compile_reason = str(
            compile_verification.metadata.get("compile_failure_reason")
            or compile_verification.classification
        )
        compile_message = compile_verification.stdout or compile_verification.stderr or compile_reason
        compile_excerpt = _compile_feedback_error_excerpt(
            compile_message,
            compile_feedback_error_chars,
        )

        if compile_verification.compile_pass:
            normalized.metadata["compile_feedback_retry_count"] = retry_count
            normalized.metadata["compile_feedback_compile_checks"] = compile_checks
            normalized.metadata["compile_feedback_passed"] = True
            normalized.metadata["compile_feedback_initial_compile_pass"] = retry_count == 0
            normalized.metadata["compile_feedback_recovered"] = retry_count > 0
            normalized.metadata["compile_feedback_retry_exhausted"] = False
            normalized.metadata["compile_feedback_last_classification"] = last_classification
            normalized.metadata["compile_feedback_last_reason"] = last_reason
            normalized.metadata["compile_feedback_last_error_excerpt"] = last_error_excerpt
            normalized.metadata["failure_stage"] = ""
            normalized.metadata["failure_reason"] = ""
            normalized.failure_reason = ""
            return normalized

        last_classification = compile_verification.classification
        last_reason = compile_reason
        last_error_excerpt = compile_excerpt
        invalid_symbols = _retry_invalid_symbols(
            normalized,
            compile_feedback=compile_excerpt,
            intrinsic_whitelist=intrinsic_whitelist,
        )
        if retry_count >= compile_feedback_retries:
            normalized.metadata["compile_feedback_retry_count"] = retry_count
            normalized.metadata["compile_feedback_compile_checks"] = compile_checks
            normalized.metadata["compile_feedback_passed"] = False
            normalized.metadata["compile_feedback_initial_compile_pass"] = False
            normalized.metadata["compile_feedback_recovered"] = False
            normalized.metadata["compile_feedback_retry_exhausted"] = True
            normalized.metadata["compile_feedback_last_classification"] = last_classification
            normalized.metadata["compile_feedback_last_reason"] = last_reason
            normalized.metadata["compile_feedback_last_error_excerpt"] = last_error_excerpt
            normalized.metadata["failure_stage"] = "compile_fail"
            normalized.metadata["failure_reason"] = compile_reason
            return GenerationResult(
                provider=normalized.provider,
                model=normalized.model,
                status="error",
                content=normalized.content,
                error=f"compile feedback retries exhausted: {compile_reason}: {compile_excerpt}",
                attempts=normalized.attempts,
                duration_s=normalized.duration_s,
                metadata=normalized.metadata,
                pool_index=normalized.pool_index,
                endpoint_name=normalized.endpoint_name,
                generation_stage="compile_fail",
                failure_reason=compile_reason,
                verification=None,
            )

        retry_count += 1
        active_prompt = render_compile_feedback_prompt(
            seed=seed,
            previous_candidate=normalized.content,
            compile_feedback=compile_excerpt,
            retry_index=retry_count,
            failure_stage="compile_fail",
            failure_reason=compile_reason,
            grounding_block=grounding_block,
            prompt_profile=prompt_profile,
            intrinsic_whitelist=intrinsic_whitelist,
            invalid_symbols=invalid_symbols,
        )


def _sorted_target_seeds(config: ProjectConfig, limit: int | None, sample_ids: set[str] | None):
    seeds = load_curated_seeds(config)
    if sample_ids is not None:
        seeds = [seed for seed in seeds if seed.sample_id in sample_ids]
    if limit is not None:
        seeds = seeds[:limit]
    return seeds


def _candidate_provider_for_endpoint(
    candidate_providers: list[object],
    endpoint_index: int,
):
    return candidate_providers[endpoint_index % len(candidate_providers)]


def _candidate_endpoint_index(seed_position: int, pool_index: int, endpoint_count: int) -> int:
    return (seed_position + pool_index) % endpoint_count


def generate_candidates(
    config: ProjectConfig,
    candidate_providers: list[object] | None = None,
    codex_provider=None,
    rejected_providers: list[object] | None = None,
    compile_runner=None,
    compile_runner_factory=None,
    limit: int | None = None,
    force: bool = False,
    sample_ids: set[str] | None = None,
    sample_overrides: dict[str, dict[str, object]] | None = None,
) -> dict[str, int]:
    del codex_provider

    endpoints = list(config.candidate_pool.endpoints)
    if not endpoints:
        raise ValueError("candidate_pool.endpoints must not be empty")
    if candidate_providers is None:
        candidate_providers = rejected_providers
    if candidate_providers is None:
        candidate_providers = [
            build_rejected_provider(endpoint, config.candidate_pool) for endpoint in endpoints
        ]
    if not candidate_providers:
        raise ValueError("candidate providers must not be empty")

    target_seeds = _sorted_target_seeds(config, limit, sample_ids)
    base_pool_size = max(1, config.candidate_pool.pool_size)
    slot_limit = max(base_pool_size, config.candidate_pool.max_pool_size or 0)
    dynamic_pool_enabled = (
        slot_limit > base_pool_size
        or config.candidate_pool.minimum_compile_pass_candidates > 0
        or config.candidate_pool.minimum_hard_negative_candidates > 0
    )
    kb = load_rvv_api_kb(config)
    sample_overrides = sample_overrides or {}
    prompt_profiles = {
        seed.sample_id: (
            _prompt_profile_override(sample_overrides.get(seed.sample_id))
            or chosen_prompt_profile(seed)
        )
        for seed in target_seeds
    }
    intrinsic_whitelists = {
        seed.sample_id: list(prompt_profile_intrinsic_whitelist(seed, prompt_profiles[seed.sample_id]))
        for seed in target_seeds
    }
    grounding_payloads = {
        seed.sample_id: select_seed_grounding(
            seed,
            prompt_profile=prompt_profiles[seed.sample_id],
            kb=kb,
            max_prototypes=config.grounding.max_prototypes_per_prompt,
            max_examples=config.grounding.max_examples_per_prompt,
            intrinsic_whitelist=intrinsic_whitelists[seed.sample_id],
        )
        for seed in target_seeds
    }
    template_candidates = {
        seed.sample_id: (
            build_template_candidate(seed, prompt_profile=prompt_profiles[seed.sample_id])
            if config.candidate_pool.enable_template_fallback
            else None
        )
        for seed in target_seeds
    }
    grounding_blocks = {
        sample_id: render_grounding_block(payload)
        for sample_id, payload in grounding_payloads.items()
    }
    records_by_sample_id = {
        item["sample_id"]: CandidateRecord.from_dict(item)
        for item in read_jsonl(config.paths.candidate_manifest)
    }
    selected_pairs_by_sample_id = _load_pair_records(config.paths.selected_pair_manifest)
    legacy_verified_by_sample_id = _load_pair_records(config.paths.verified_manifest)

    generated_candidate_count = 0
    skipped_seed_count = 0
    failed_candidate_count = 0
    worker_count = max(1, min(config.candidate_pool.parallel_workers, len(target_seeds) or 1))
    max_inflight_per_endpoint = max(1, config.candidate_pool.max_inflight_per_endpoint)
    endpoint_semaphores = {
        endpoint.name: threading.Semaphore(max_inflight_per_endpoint)
        for endpoint in endpoints
    }
    state_lock = threading.Lock()
    thread_local = threading.local()

    def get_compile_gate_runner():
        if not config.candidate_pool.compile_gate_enabled:
            return None
        runner = getattr(thread_local, "compile_gate_runner", None)
        if runner is None:
            if compile_runner_factory is not None:
                runner = compile_runner_factory()
            elif compile_runner is not None:
                runner = compile_runner
            else:
                runner = create_remote_runner(config)
            thread_local.compile_gate_runner = runner
        return runner

    def run_seed(seed_position_seed: tuple[int, object]) -> tuple[int, int, int]:
        seed_position, seed = seed_position_seed
        prompt_profile = prompt_profiles[seed.sample_id]
        intrinsic_whitelist = intrinsic_whitelists[seed.sample_id]
        grounding_block = grounding_blocks[seed.sample_id]
        prompt = render_prompt(
            seed,
            grounding_block=grounding_block,
            prompt_profile=prompt_profile,
            intrinsic_whitelist=intrinsic_whitelist,
        )

        with state_lock:
            current = records_by_sample_id.get(seed.sample_id)
            if force or current is None:
                current = _build_candidate_record(seed, prompt)
                records_by_sample_id[seed.sample_id] = current
                if selected_pairs_by_sample_id.pop(seed.sample_id, None) is not None:
                    _persist_pair_records(config.paths.selected_pair_manifest, selected_pairs_by_sample_id)
                if legacy_verified_by_sample_id.pop(seed.sample_id, None) is not None:
                    _persist_pair_records(config.paths.verified_manifest, legacy_verified_by_sample_id)
                _persist_candidate_records(config, records_by_sample_id)
            else:
                current = _sync_record_from_seed(current, seed, prompt)
                records_by_sample_id[seed.sample_id] = current

            if _candidate_pool_generation_complete(
                current,
                base_pool_size=base_pool_size,
                slot_limit=slot_limit,
                dynamic_pool_enabled=dynamic_pool_enabled,
                config=config,
            ) and not force:
                _persist_candidate_records(config, records_by_sample_id)
                return 0, 1, 0

        existing_by_index: dict[int, GenerationResult] = {
            candidate.pool_index: candidate
            for candidate in current.sorted_candidate_pool()
            if candidate.pool_index is not None
        }
        local_generated = 0
        local_failed = 0

        for pool_index in range(slot_limit):
            if (
                dynamic_pool_enabled
                and pool_index not in existing_by_index
                and _candidate_pool_targets_met(list(existing_by_index.values()), config)
            ):
                break
            if pool_index in existing_by_index and not force:
                continue
            if pool_index == 0 and template_candidates[seed.sample_id] is not None:
                template_code, template_id = template_candidates[seed.sample_id]
                template_result = GenerationResult(
                    provider="deterministic_template",
                    model=template_id,
                    status="ok",
                    content=template_code,
                    attempts=1,
                )
                normalized = _normalize_generation_result(
                    seed,
                    template_result,
                    pool_index=pool_index,
                    endpoint_name="template",
                    prompt_profile=prompt_profile,
                    config=config,
                    kb=kb,
                )
                normalized.metadata["template_rewrite_id"] = template_id
                normalized.metadata["template_rewrite_used"] = True
                normalized.metadata["grounding_kb_source"] = grounding_payloads[seed.sample_id].get(
                    "kb_source", ""
                )
                normalized.metadata["grounding_kb_version"] = grounding_payloads[seed.sample_id].get(
                    "kb_version", ""
                )
                normalized.metadata["prompt_intrinsic_whitelist"] = intrinsic_whitelist
                normalized.metadata["grounded_prototypes"] = [
                    item["name"]
                    for item in grounding_payloads[seed.sample_id].get("prototype_entries", [])
                ]
                normalized.metadata["grounded_examples"] = [
                    item["id"]
                    for item in grounding_payloads[seed.sample_id].get("example_entries", [])
                ]
                if config.candidate_pool.compile_gate_enabled:
                    compile_gate_runner = get_compile_gate_runner()
                    normalized = _run_candidate_compile_gate(
                        config,
                        seed,
                        prompt,
                        grounding_block,
                        prompt_profile,
                        intrinsic_whitelist,
                        kb,
                        type(
                            "TemplateProvider",
                            (),
                            {
                                "generate": lambda self, active_prompt, system_prompt="": template_result,
                            },
                        )(),
                        endpoint_name="template",
                        pool_index=pool_index,
                        runner=compile_gate_runner,
                    )
                    normalized.metadata["template_rewrite_id"] = template_id
                    normalized.metadata["template_rewrite_used"] = True
                    normalized.metadata["grounding_kb_source"] = grounding_payloads[seed.sample_id].get(
                        "kb_source", ""
                    )
                    normalized.metadata["grounding_kb_version"] = grounding_payloads[seed.sample_id].get(
                        "kb_version", ""
                    )
                    normalized.metadata["prompt_intrinsic_whitelist"] = intrinsic_whitelist
                    normalized.metadata["grounded_prototypes"] = [
                        item["name"]
                        for item in grounding_payloads[seed.sample_id].get("prototype_entries", [])
                    ]
                    normalized.metadata["grounded_examples"] = [
                        item["id"]
                        for item in grounding_payloads[seed.sample_id].get("example_entries", [])
                    ]
                existing_by_index[pool_index] = normalized
                current.candidate_pool = [existing_by_index[index] for index in sorted(existing_by_index)]
                current.selection_status = "pending"
                current.selection_policy = ""
                current.chosen_pool_index = None
                current.rejected_pool_index = None
                with state_lock:
                    records_by_sample_id[seed.sample_id] = current
                    _persist_candidate_records(config, records_by_sample_id)
                local_generated += 1
                if (
                    normalized.status != "ok"
                    or normalized.generation_stage != READY_FOR_VERIFICATION_STAGE
                ):
                    local_failed += 1
                continue
            endpoint_index = _candidate_endpoint_index(seed_position, pool_index, len(endpoints))
            endpoint = endpoints[endpoint_index]
            provider = _candidate_provider_for_endpoint(candidate_providers, endpoint_index)
            compile_gate_runner = get_compile_gate_runner()
            with endpoint_semaphores[endpoint.name]:
                normalized = _run_candidate_compile_gate(
                    config,
                    seed,
                    prompt,
                    grounding_block,
                    prompt_profile,
                    intrinsic_whitelist,
                    kb,
                    provider,
                    endpoint_name=endpoint.name,
                    pool_index=pool_index,
                    runner=compile_gate_runner,
                )
            normalized.metadata["grounding_kb_source"] = grounding_payloads[seed.sample_id].get(
                "kb_source", ""
            )
            normalized.metadata["grounding_kb_version"] = grounding_payloads[seed.sample_id].get(
                "kb_version", ""
            )
            normalized.metadata["prompt_intrinsic_whitelist"] = intrinsic_whitelist
            normalized.metadata["grounded_prototypes"] = [
                item["name"]
                for item in grounding_payloads[seed.sample_id].get("prototype_entries", [])
            ]
            normalized.metadata["grounded_examples"] = [
                item["id"]
                for item in grounding_payloads[seed.sample_id].get("example_entries", [])
            ]
            existing_by_index[pool_index] = normalized
            current.candidate_pool = [existing_by_index[index] for index in sorted(existing_by_index)]
            current.selection_status = "pending"
            current.selection_policy = ""
            current.chosen_pool_index = None
            current.rejected_pool_index = None
            with state_lock:
                records_by_sample_id[seed.sample_id] = current
                _persist_candidate_records(config, records_by_sample_id)
            local_generated += 1
            if (
                normalized.status != "ok"
                or normalized.generation_stage != READY_FOR_VERIFICATION_STAGE
            ):
                local_failed += 1
        return local_generated, 0, local_failed

    if worker_count == 1:
        for item in enumerate(target_seeds):
            generated, skipped, failed = run_seed(item)
            generated_candidate_count += generated
            skipped_seed_count += skipped
            failed_candidate_count += failed
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(run_seed, item) for item in enumerate(target_seeds)]
            for future in as_completed(futures):
                generated, skipped, failed = future.result()
                generated_candidate_count += generated
                skipped_seed_count += skipped
                failed_candidate_count += failed

    completed_seed_count = 0
    partial_seed_count = 0
    for seed in target_seeds:
        record = records_by_sample_id.get(seed.sample_id)
        if _candidate_pool_generation_complete(
            record,
            base_pool_size=base_pool_size,
            slot_limit=slot_limit,
            dynamic_pool_enabled=dynamic_pool_enabled,
            config=config,
        ):
            completed_seed_count += 1
        elif record is not None and record.candidate_pool:
            partial_seed_count += 1

    return {
        "seed_count": len(target_seeds),
        "pool_target_count": len(target_seeds) * slot_limit,
        "generated_candidate_count": generated_candidate_count,
        "completed_seed_count": completed_seed_count,
        "partial_seed_count": partial_seed_count,
        "skipped_seed_count": skipped_seed_count,
        "failed_candidate_count": failed_candidate_count,
    }
