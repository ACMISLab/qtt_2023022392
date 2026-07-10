from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import shlex
import threading
import textwrap
from uuid import uuid4

from rvv_sft.config import ProjectConfig
from rvv_sft.generation_pipeline import READY_FOR_VERIFICATION_STAGE
from rvv_sft.io_utils import (
    parse_benchmark_metrics,
    parse_cycles,
    read_jsonl,
    resolve_workspace_path,
    write_jsonl_atomic,
)
from rvv_sft.models import CandidateRecord, GenerationResult, VerificationResult, VerifiedPairRecord
from rvv_sft.remote import RemoteRunner, create_remote_runner
from rvv_sft.validation_templates import infer_effective_validation_tier, materialize_validation


SELECTION_POLICY = (
    "semantic_valid_then_fastest_benchmark_then_first_valid__"
    "preferred_error_order_then_perf_regression_then_other_invalid"
)


def _support_files(config: ProjectConfig, validation: dict[str, object]) -> dict[str, str]:
    files: dict[str, str] = {}
    for rel_path in validation.get("support_files", []) or []:
        local_path = resolve_workspace_path(config.root_dir, str(rel_path))
        files[local_path.name] = local_path.read_text(encoding="utf-8")
    for name, content in (validation.get("inline_files", {}) or {}).items():
        files[str(name)] = str(content)
    return files


def _job_script(
    compile_cmd: str,
    test_cmd: str,
    benchmark_cmd: str,
    compile_timeout_s: int,
    test_timeout_s: int,
    benchmark_timeout_s: int,
) -> str:
    def wrapped(command: str, timeout_s: int) -> str:
        if not command:
            return 'printf "__RVV_SKIPPED=1\\n"'
        return (
            f'output="$(timeout {timeout_s}s bash -lc {shlex.quote(command)} 2>&1)"; '
            "status=$?; "
            'printf "__RVV_EXIT=%s\\n" "$status"; '
            'printf "__RVV_OUT_B64=%s\\n" "$(printf "%s" "$output" | base64 -w0)"'
        )

    return textwrap.dedent(
        f"""\
        #!/usr/bin/env bash
        set +e

        printf "__RVV_STAGE=compile\\n"
        {wrapped(compile_cmd, compile_timeout_s)}
        printf "__RVV_STAGE=test\\n"
        {wrapped(test_cmd, test_timeout_s)}
        printf "__RVV_STAGE=benchmark\\n"
        {wrapped(benchmark_cmd, benchmark_timeout_s)}
        """
    )


def _parse_markers(output: str) -> dict[str, dict[str, str]]:
    sections: dict[str, dict[str, str]] = {}
    current = ""
    for line in output.splitlines():
        if line.startswith("__RVV_STAGE="):
            current = line.split("=", 1)[1]
            sections[current] = {}
            continue
        if current and line.startswith("__RVV_EXIT="):
            sections[current]["exit"] = line.split("=", 1)[1]
        elif current and line.startswith("__RVV_OUT_B64="):
            sections[current]["out_b64"] = line.split("=", 1)[1]
        elif current and line.startswith("__RVV_SKIPPED=1"):
            sections[current]["skipped"] = "1"
    return sections


def _decode_output(sections: dict[str, dict[str, str]], stage: str) -> tuple[int | None, str]:
    data = sections.get(stage, {})
    if data.get("skipped") == "1":
        return None, ""
    encoded = data.get("out_b64", "")
    decoded = base64.b64decode(encoded).decode("utf-8") if encoded else ""
    exit_code = int(data["exit"]) if "exit" in data else None
    return exit_code, decoded


def _classify_compile_error(stderr: str, candidate_code: str) -> str:
    lowered = stderr.lower()
    if "implicit declaration" in lowered or "undeclared" in lowered or "unknown type name" in lowered:
        if "v" in candidate_code or "__riscv_" in lowered or "riscv_vector" in lowered:
            return "hallucinated_intrinsic"
    return "compile_error"


def classify_compile_failure_reason(stderr: str, candidate_code: str) -> str:
    lowered = stderr.lower()
    if "implicit declaration" in lowered or "undeclared" in lowered:
        if "__riscv_" in lowered or "__riscv_" in candidate_code or "riscv_vector" in lowered:
            return "hallucinated_intrinsic"
    if (
        "too many arguments" in lowered
        or "too few arguments" in lowered
        or ("mask" in lowered and "argument" in lowered)
        or ("vbool" in lowered and "argument" in lowered)
    ):
        return "masked_signature_error"
    if (
        "incompatible type for argument" in lowered
        or "incompatible types when assigning" in lowered
        or "invalid initializer" in lowered
        or "cannot convert" in lowered
        or "conversion to non-scalar type requested" in lowered
    ):
        return "type_or_lmul_mismatch"
    if (
        "riscv_vector.h" in lowered
        or ("unknown type name" in lowered and ("vint" in candidate_code or "vbool" in candidate_code))
        or ("unknown type name" in lowered and "__riscv_" in candidate_code)
    ):
        return "missing_header_or_typedef"
    return "other_compile_error"


def _run_candidate_verification(
    config: ProjectConfig,
    runner: RemoteRunner,
    record: CandidateRecord,
    provider_name: str,
    model_name: str,
    candidate_code: str,
    kind: str,
    compile_only: bool = False,
) -> VerificationResult:
    validation = dict(record.validation)
    if compile_only:
        validation["validation_tier"] = "compile_only"
    materialized_validation = materialize_validation(
        config=config,
        validation=validation,
        seed_code=record.seed_code,
        headers=record.headers,
        candidate_code=candidate_code,
    )
    validation_tier = infer_effective_validation_tier(materialized_validation)
    session_name = f"reward_session_{record.sample_id}_{kind}_{uuid4().hex[:8]}"
    files = {
        "candidate.c": candidate_code,
        "reference.c": record.seed_code,
        **_support_files(config, materialized_validation),
    }
    params = {
        "candidate_path": "./candidate.c",
        "reference_path": "./reference.c",
        "object_path": "./candidate.o",
        "binary_path": "./candidate.bin",
        "march": config.remote.march,
        "mabi": config.remote.mabi,
        "sample_id": record.sample_id,
        "kind": kind,
        "session_dir": config.remote.remote_base_dir,
    }
    compile_template = str(
        materialized_validation.get("compile_command_template", config.remote.compile_command_template)
    )
    test_template = str(
        materialized_validation.get("test_command_template", config.remote.test_command_template)
    )
    benchmark_template = str(
        materialized_validation.get(
            "benchmark_command_template", config.remote.benchmark_command_template
        )
    )
    script = _job_script(
        compile_template.format(**params),
        "" if compile_only else test_template.format(**params) if test_template else "",
        "" if compile_only else benchmark_template.format(**params) if benchmark_template else "",
        config.remote.compile_timeout_s,
        config.remote.test_timeout_s,
        config.remote.benchmark_timeout_s,
    )
    result = runner.run_job(
        session_name=session_name,
        files=files,
        script_text=script,
        timeout_s=max(
            config.remote.compile_timeout_s,
            config.remote.test_timeout_s,
            config.remote.benchmark_timeout_s,
        )
        + config.remote.kill_grace_s,
    )
    sections = _parse_markers(result.stdout)
    compile_exit, compile_out = _decode_output(sections, "compile")
    test_exit, test_out = _decode_output(sections, "test")
    benchmark_exit, benchmark_out = _decode_output(sections, "benchmark")

    compile_pass = compile_exit == 0
    test_pass = None if test_exit is None else test_exit == 0
    benchmark_pass = None if benchmark_exit is None else benchmark_exit == 0
    benchmark_metrics = parse_benchmark_metrics(benchmark_out) if benchmark_out else {}
    benchmark_cycles = None
    if benchmark_out:
        benchmark_cycles = parse_cycles(benchmark_out)

    if not compile_pass:
        classification = _classify_compile_error(compile_out or result.stderr, candidate_code)
        status = "invalid"
        compile_failure_reason = classify_compile_failure_reason(
            compile_out or result.stderr, candidate_code
        )
    elif test_exit is not None and test_pass is False:
        classification = "semantic_bug"
        status = "invalid"
        compile_failure_reason = ""
    else:
        classification = "valid"
        status = "valid"
        compile_failure_reason = ""

    return VerificationResult(
        provider=provider_name,
        model=model_name,
        status=status,
        compile_pass=compile_pass,
        test_pass=test_pass,
        benchmark_pass=benchmark_pass,
        benchmark_cycles=benchmark_cycles,
        classification=classification,
        stdout="\n".join(part for part in [compile_out, test_out, benchmark_out] if part),
        stderr=result.stderr,
        metadata={
            "session_name": session_name,
            "duration_s": result.duration_s,
            "validation_template_id": materialized_validation.get("template_id", ""),
            "validation_tier": validation_tier,
            "compile_only_gate": compile_only,
            "compile_failure_reason": compile_failure_reason,
            "compile_command_template": compile_template,
            "test_command_template": test_template,
            "benchmark_command_template": benchmark_template,
            "benchmark_metrics": benchmark_metrics,
        },
    )


def compile_check_candidate(
    config: ProjectConfig,
    runner: RemoteRunner,
    record: CandidateRecord,
    provider_name: str,
    model_name: str,
    candidate_code: str,
    kind: str,
) -> VerificationResult:
    return _run_candidate_verification(
        config=config,
        runner=runner,
        record=record,
        provider_name=provider_name,
        model_name=model_name,
        candidate_code=candidate_code,
        kind=kind,
        compile_only=True,
    )


def _verify_candidate(
    config: ProjectConfig,
    runner: RemoteRunner,
    record: CandidateRecord,
    provider_name: str,
    model_name: str,
    candidate_code: str,
    kind: str,
) -> VerificationResult:
    return _run_candidate_verification(
        config=config,
        runner=runner,
        record=record,
        provider_name=provider_name,
        model_name=model_name,
        candidate_code=candidate_code,
        kind=kind,
        compile_only=False,
    )


def _persist_candidate_records(
    config: ProjectConfig,
    records_by_sample_id: dict[str, CandidateRecord],
) -> None:
    ordered = sorted(records_by_sample_id.values(), key=lambda item: item.sample_id)
    write_jsonl_atomic(config.paths.candidate_manifest, [item.to_dict() for item in ordered])


def _persist_pair_records(path, records_by_sample_id: dict[str, VerifiedPairRecord]) -> None:
    ordered = sorted(records_by_sample_id.values(), key=lambda item: item.sample_id)
    write_jsonl_atomic(path, [item.to_dict() for item in ordered])


def _load_pair_records(path) -> dict[str, VerifiedPairRecord]:
    return {
        item["sample_id"]: VerifiedPairRecord.from_dict(item)
        for item in read_jsonl(path)
    }


def _local_generation_failure_verification(candidate: GenerationResult) -> VerificationResult:
    classification = candidate.failure_reason or candidate.generation_stage or "generation_invalid"
    return VerificationResult(
        provider=candidate.provider,
        model=candidate.model,
        status="invalid",
        compile_pass=False,
        test_pass=None,
        benchmark_pass=None,
        benchmark_cycles=None,
        classification=classification,
        stdout="",
        stderr=candidate.error,
        metadata={
            "local_gate": True,
            "generation_stage": candidate.generation_stage,
            "failure_reason": candidate.failure_reason,
            "validation_tier": "compile_only",
            "validation_template_id": "",
        },
    )


def _is_semantic_valid(verification: VerificationResult) -> bool:
    return verification.compile_pass and verification.test_pass is not False


def _candidate_requires_remote_verification(candidate: GenerationResult) -> bool:
    return (
        candidate.status == "ok"
        and candidate.generation_stage == READY_FOR_VERIFICATION_STAGE
        and candidate.verification is None
    )


def _copy_verification_with_classification(
    verification: VerificationResult,
    classification: str,
) -> VerificationResult:
    return VerificationResult(
        provider=verification.provider,
        model=verification.model,
        status=verification.status,
        compile_pass=verification.compile_pass,
        test_pass=verification.test_pass,
        benchmark_pass=verification.benchmark_pass,
        benchmark_cycles=verification.benchmark_cycles,
        classification=classification,
        stdout=verification.stdout,
        stderr=verification.stderr,
        metadata=dict(verification.metadata),
    )


def _select_chosen(record: CandidateRecord) -> tuple[GenerationResult, VerificationResult] | None:
    valid_candidates: list[tuple[GenerationResult, VerificationResult]] = []
    for candidate in record.sorted_candidate_pool():
        if candidate.verification is None:
            continue
        if _is_semantic_valid(candidate.verification):
            valid_candidates.append((candidate, candidate.verification))
    if not valid_candidates:
        return None

    benchmarked = [
        item
        for item in valid_candidates
        if item[1].benchmark_pass is True and item[1].benchmark_cycles is not None
    ]
    if benchmarked:
        benchmarked.sort(
            key=lambda item: (
                item[1].benchmark_cycles if item[1].benchmark_cycles is not None else 0,
                item[0].pool_index if item[0].pool_index is not None else 0,
            )
        )
        return benchmarked[0]

    valid_candidates.sort(
        key=lambda item: item[0].pool_index if item[0].pool_index is not None else 0
    )
    return valid_candidates[0]


def _rank_invalid_candidate(
    config: ProjectConfig,
    candidate: GenerationResult,
    verification: VerificationResult,
) -> tuple[int, int]:
    if verification.classification in config.quality.preferred_error_order:
        return (
            config.quality.preferred_error_order.index(verification.classification),
            candidate.pool_index if candidate.pool_index is not None else 0,
        )
    return (
        len(config.quality.preferred_error_order),
        candidate.pool_index if candidate.pool_index is not None else 0,
    )


def _select_rejected(
    config: ProjectConfig,
    record: CandidateRecord,
    chosen_candidate: GenerationResult,
    chosen_verification: VerificationResult,
) -> tuple[GenerationResult, VerificationResult] | None:
    invalid_candidates: list[tuple[GenerationResult, VerificationResult]] = []
    perf_regressions: list[tuple[GenerationResult, VerificationResult]] = []
    chosen_cycles = chosen_verification.benchmark_cycles

    for candidate in record.sorted_candidate_pool():
        if candidate.pool_index == chosen_candidate.pool_index or candidate.verification is None:
            continue
        verification = candidate.verification
        if not _is_semantic_valid(verification):
            invalid_candidates.append((candidate, verification))
            continue
        if (
            chosen_cycles is not None
            and verification.benchmark_cycles is not None
            and verification.benchmark_cycles > int(chosen_cycles * config.quality.perf_regression_ratio)
        ):
            perf_regressions.append(
                (candidate, _copy_verification_with_classification(verification, "perf_regression"))
            )

    if invalid_candidates:
        invalid_candidates.sort(key=lambda item: _rank_invalid_candidate(config, item[0], item[1]))
        return invalid_candidates[0]

    if perf_regressions:
        perf_regressions.sort(
            key=lambda item: (
                -(item[1].benchmark_cycles or 0),
                item[0].pool_index if item[0].pool_index is not None else 0,
            )
        )
        return perf_regressions[0]

    return None


def verify_remote(
    config: ProjectConfig,
    runner: RemoteRunner | None = None,
    runner_factory=None,
    parallel_workers: int | None = None,
    limit: int | None = None,
    force: bool = False,
    sample_ids: set[str] | None = None,
) -> dict[str, int]:
    candidate_records = [
        CandidateRecord.from_dict(item) for item in read_jsonl(config.paths.candidate_manifest)
    ]
    if sample_ids is not None:
        candidate_records = [record for record in candidate_records if record.sample_id in sample_ids]
    if limit is not None:
        candidate_records = candidate_records[:limit]

    records_by_sample_id = {record.sample_id: record for record in candidate_records}
    selected_pairs_by_sample_id = _load_pair_records(config.paths.selected_pair_manifest)
    legacy_verified_by_sample_id = _load_pair_records(config.paths.verified_manifest)
    verified_count = 0
    skipped_count = 0
    rejected_count = 0
    worker_count = max(
        1,
        min(
            parallel_workers if parallel_workers is not None else config.remote.parallel_workers,
            len(candidate_records) or 1,
        ),
    )
    state_lock = threading.Lock()
    thread_local = threading.local()

    def get_runner():
        active_runner = getattr(thread_local, "runner", None)
        if active_runner is None:
            if runner_factory is not None:
                active_runner = runner_factory()
            elif runner is not None:
                active_runner = runner
            else:
                active_runner = create_remote_runner(config)
            thread_local.runner = active_runner
        return active_runner

    def run_record(record: CandidateRecord) -> tuple[int, int, int]:
        with state_lock:
            has_selected_pair = (
                record.sample_id in selected_pairs_by_sample_id
                or record.sample_id in legacy_verified_by_sample_id
            )
            if has_selected_pair and not force:
                return 0, 1, 0

            if force:
                if selected_pairs_by_sample_id.pop(record.sample_id, None) is not None:
                    _persist_pair_records(config.paths.selected_pair_manifest, selected_pairs_by_sample_id)
                if legacy_verified_by_sample_id.pop(record.sample_id, None) is not None:
                    _persist_pair_records(config.paths.verified_manifest, legacy_verified_by_sample_id)
                record.selection_status = "pending"
                record.selection_policy = ""
                record.chosen_pool_index = None
                record.rejected_pool_index = None
                for candidate in record.candidate_pool:
                    candidate.verification = None
                records_by_sample_id[record.sample_id] = record
                _persist_candidate_records(config, records_by_sample_id)

        active_runner = None
        for candidate in record.sorted_candidate_pool():
            if candidate.verification is not None and not force:
                continue
            if candidate.status != "ok" or candidate.generation_stage != READY_FOR_VERIFICATION_STAGE:
                candidate.verification = _local_generation_failure_verification(candidate)
                with state_lock:
                    records_by_sample_id[record.sample_id] = record
                    _persist_candidate_records(config, records_by_sample_id)
                continue
            if active_runner is None:
                active_runner = get_runner()
            candidate.verification = _verify_candidate(
                config,
                active_runner,
                record,
                candidate.provider,
                candidate.model,
                candidate.content,
                f"pool_{candidate.pool_index if candidate.pool_index is not None else 'unknown'}",
            )
            with state_lock:
                records_by_sample_id[record.sample_id] = record
                _persist_candidate_records(config, records_by_sample_id)

        selected_chosen = _select_chosen(record)
        record.selection_policy = SELECTION_POLICY
        if selected_chosen is None:
            record.selection_status = "no_valid_chosen"
            record.chosen_pool_index = None
            record.rejected_pool_index = None
            with state_lock:
                records_by_sample_id[record.sample_id] = record
                _persist_candidate_records(config, records_by_sample_id)
            return 0, 0, 1

        chosen_candidate, chosen_verification = selected_chosen
        record.chosen_pool_index = chosen_candidate.pool_index

        selected_rejected = _select_rejected(config, record, chosen_candidate, chosen_verification)
        if selected_rejected is None:
            record.selection_status = "no_rejected_candidate"
            record.rejected_pool_index = None
            with state_lock:
                records_by_sample_id[record.sample_id] = record
                _persist_candidate_records(config, records_by_sample_id)
            return 0, 0, 1

        rejected_candidate, rejected_verification = selected_rejected
        record.selection_status = "pair_selected"
        record.rejected_pool_index = rejected_candidate.pool_index
        with state_lock:
            records_by_sample_id[record.sample_id] = record
            _persist_candidate_records(config, records_by_sample_id)
            selected_pairs_by_sample_id[record.sample_id] = VerifiedPairRecord(
                sample_id=record.sample_id,
                split=record.split,
                family=record.family,
                domain=record.domain,
                source_origin=record.source_origin,
                prompt=record.prompt,
                chosen=chosen_candidate.content,
                rejected=rejected_candidate.content,
                chosen_model=chosen_candidate.model,
                rejected_model=rejected_candidate.model,
                rejected_error_type=rejected_verification.classification,
                system=record.system,
                tags=record.tags,
                seed_code=record.seed_code,
                headers=record.headers,
                validation_template_id=str(chosen_verification.metadata.get("validation_template_id", "")),
                validation_tier=str(chosen_verification.metadata.get("validation_tier", "compile_only")),
                chosen_pool_index=chosen_candidate.pool_index,
                rejected_pool_index=rejected_candidate.pool_index,
                candidate_pool_size=len(record.candidate_pool),
                selection_policy=SELECTION_POLICY,
                chosen_verification=chosen_verification,
                rejected_verification=rejected_verification,
            )
            _persist_pair_records(config.paths.selected_pair_manifest, selected_pairs_by_sample_id)
        return 1, 0, 0

    if worker_count == 1:
        for record in candidate_records:
            verified, skipped, rejected = run_record(record)
            verified_count += verified
            skipped_count += skipped
            rejected_count += rejected
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(run_record, record) for record in candidate_records]
            for future in as_completed(futures):
                verified, skipped, rejected = future.result()
                verified_count += verified
                skipped_count += skipped
                rejected_count += rejected

    return {
        "candidate_count": len(candidate_records),
        "verified_count": verified_count,
        "skipped_count": skipped_count,
        "rejected_count": rejected_count,
    }
