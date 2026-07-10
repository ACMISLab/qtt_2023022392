from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rvv_sft.config import (
    EndpointConfig,
    ProjectConfig,
    RejectedModelConfig,
    load_config,
)
from rvv_sft.generation_pipeline import READY_FOR_VERIFICATION_STAGE, _evaluate_candidate_text
from rvv_sft.grounding import load_rvv_api_kb
from rvv_sft.io_utils import normalize_code, read_jsonl, write_json_atomic, write_jsonl_atomic
from rvv_sft.models import CandidateRecord, GenerationResult, SeedRecord
from rvv_sft.prompts import chosen_prompt_profile
from rvv_sft.providers import OpenAICompatibleProvider
from rvv_sft.remote import create_local_runner
from rvv_sft.seeds import load_curated_seeds
from rvv_sft.validation_templates import (
    build_validation_spec,
    infer_effective_validation_tier,
    validation_tier_rank,
)
from rvv_sft.verification_pipeline import (
    _local_generation_failure_verification,
    _verify_candidate,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval-rvv-sft-semantic-testset")
    parser.add_argument(
        "--config",
        default="configs/semantic_eval_test.json",
    )
    parser.add_argument(
        "--dataset-path",
        default="dataset/dataset.test.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
    )
    parser.add_argument(
        "--label",
        required=True,
        help="evaluation label, e.g. gold/base/merged",
    )
    parser.add_argument(
        "--source",
        choices=("gold", "model"),
        required=True,
    )
    parser.add_argument("--base-url", default="")
    parser.add_argument("--served-model-name", default="Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--parallel-workers", type=int, default=4)
    parser.add_argument("--riscv-cc", default="")
    parser.add_argument("--qemu-bin", default="")
    parser.add_argument("--qemu-cpu", default="max")
    return parser


def _resolve_tool(name: str, explicit: str) -> str:
    if explicit:
        return explicit
    resolved = shutil.which(name)
    if not resolved:
        raise FileNotFoundError(f"required executable not found in PATH: {name}")
    return resolved


def _prepare_local_config(
    config_path: Path,
    *,
    cwd: Path,
) -> ProjectConfig:
    config = load_config(config_path, cwd=cwd)
    return replace(
        config,
        remote=replace(
            config.remote,
            keep_remote_sessions=False,
        ),
    )


def _prepare_local_validation(
    seed: SeedRecord,
    *,
    riscv_cc: str,
    qemu_bin: str,
    qemu_cpu: str,
) -> tuple[dict[str, Any], str]:
    validation = dict(seed.validation)
    source_tier = infer_effective_validation_tier(validation)
    compile_only_template = (
        f"{riscv_cc} -O3 -static {{march}} {{mabi}} -std=c11 -I. -c candidate_unit.c -o {{object_path}}"
    )
    linked_template = (
        f"{riscv_cc} -O3 -static {{march}} {{mabi}} -std=c11 -I. "
        "candidate_unit.c reference_unit.c validation_driver.c validation_runtime.c "
        "-lm -o {binary_path}"
    )
    test_template = f"{qemu_bin} -cpu {qemu_cpu} ./candidate.bin --mode test"
    prepared = dict(validation)
    prepared["source_template_id"] = str(validation.get("template_id", "") or "")
    prepared["template_id"] = "compile_only_fallback"
    prepared["source_validation_tier"] = source_tier
    if validation_tier_rank(source_tier) >= validation_tier_rank("differential"):
        prepared["validation_tier"] = "differential"
        prepared["compile_command_template"] = linked_template
        prepared["test_command_template"] = test_template
        prepared["benchmark_command_template"] = ""
        semantic_mode = "differential"
    else:
        prepared["validation_tier"] = "compile_only"
        prepared["compile_command_template"] = compile_only_template
        prepared["test_command_template"] = ""
        prepared["benchmark_command_template"] = ""
        semantic_mode = "compile_only"
    return prepared, semantic_mode


def _load_seed_map(config: ProjectConfig) -> dict[str, SeedRecord]:
    return {seed.sample_id: seed for seed in load_curated_seeds(config)}


def _extract_seed_code_from_prompt(prompt: str) -> str:
    marker = "### Scalar Function:\n"
    if marker not in prompt:
        return ""
    return prompt.split(marker, 1)[1].strip()


def _build_fallback_seed(item: dict[str, Any]) -> SeedRecord | None:
    metadata = dict(item.get("metadata", {}))
    sample_id = str(metadata.get("sample_id", "")).strip()
    if not sample_id:
        return None
    prompt = str(item.get("prompt") or item["messages"][0]["content"])
    seed_code = str(metadata.get("seed_code", "") or "").strip()
    if not seed_code:
        seed_code = _extract_seed_code_from_prompt(prompt)
    if not seed_code:
        return None
    split = str(item.get("split", metadata.get("split", "test")) or "test")
    return SeedRecord(
        sample_id=sample_id,
        seed_code=seed_code,
        family=str(metadata.get("family", sample_id) or sample_id),
        domain=str(metadata.get("domain", "unknown") or "unknown"),
        source_origin=str(metadata.get("source_origin", "dataset_fallback") or "dataset_fallback"),
        headers=list(metadata.get("headers", []) or []),
        system="",
        tags=[],
        prompt_context="",
        validation=build_validation_spec(seed_code, None),
        split=split,
    )


def _build_candidate_record(
    seed: SeedRecord,
    prompt: str,
    validation: dict[str, Any],
) -> CandidateRecord:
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
        validation=validation,
        candidate_pool=[],
    )


def _gold_generation_result(record: dict[str, Any]) -> GenerationResult:
    return GenerationResult(
        provider="dataset_gold",
        model="dataset_gold",
        status="ok",
        content=str(record.get("response", "")),
        attempts=1,
        duration_s=0.0,
        metadata={"source": "gold_response"},
    )


def _model_generation_result(
    provider: OpenAICompatibleProvider,
    prompt: str,
) -> GenerationResult:
    return provider.generate(prompt)


def _evaluate_one(
    *,
    item: dict[str, Any],
    seed: SeedRecord,
    config: ProjectConfig,
    kb: dict[str, Any],
    source: str,
    label: str,
    provider: OpenAICompatibleProvider | None,
    riscv_cc: str,
    qemu_bin: str,
    qemu_cpu: str,
) -> dict[str, Any]:
    prompt = str(item.get("prompt") or item["messages"][0]["content"])
    expected_response = str(item.get("response") or item["messages"][-1]["content"])
    prompt_profile = chosen_prompt_profile(seed)
    prepared_validation, semantic_mode = _prepare_local_validation(
        seed,
        riscv_cc=riscv_cc,
        qemu_bin=qemu_bin,
        qemu_cpu=qemu_cpu,
    )
    candidate_record = _build_candidate_record(seed, prompt, prepared_validation)
    generation = (
        _gold_generation_result(item)
        if source == "gold"
        else _model_generation_result(provider, prompt)  # type: ignore[arg-type]
    )

    result: dict[str, Any] = {
        "id": str(item.get("id", "")),
        "sample_id": seed.sample_id,
        "label": label,
        "source": source,
        "prompt_profile": prompt_profile,
        "semantic_mode": semantic_mode,
        "expected_model": str(item.get("metadata", {}).get("model", "")),
        "provider_status": generation.status,
        "provider_error": generation.error,
        "duration_s": generation.duration_s,
        "response_chars": len(generation.content),
        "gold_response_chars": len(expected_response),
    }

    if generation.status != "ok":
        gated = GenerationResult(
            provider=generation.provider,
            model=generation.model,
            status=generation.status,
            content=generation.content,
            error=generation.error,
            attempts=generation.attempts,
            duration_s=generation.duration_s,
            metadata=dict(generation.metadata),
            generation_stage="no_output",
            failure_reason=generation.error or "provider_error",
        )
        verification = _local_generation_failure_verification(gated)
        result.update(
            {
                "generation_stage": gated.generation_stage,
                "failure_reason": gated.failure_reason,
                "normalized_response": "",
                "exact_match": False,
                "verification": verification.to_dict(),
            }
        )
        return result

    stage, reason, sanitized_content, gate_metadata = _evaluate_candidate_text(
        seed,
        generation.content,
        prompt_profile,
        config=config,
        kb=kb,
    )
    normalized_expected = normalize_code(expected_response)
    normalized_actual = normalize_code(sanitized_content) if sanitized_content else ""
    result.update(
        {
            "generation_stage": stage,
            "failure_reason": reason,
            "normalized_response": sanitized_content,
            "exact_match": bool(normalized_actual and normalized_actual == normalized_expected),
            "gate_metadata": gate_metadata,
        }
    )

    gated = GenerationResult(
        provider=generation.provider,
        model=generation.model,
        status=generation.status,
        content=sanitized_content,
        error=generation.error,
        attempts=generation.attempts,
        duration_s=generation.duration_s,
        metadata={**dict(generation.metadata), **gate_metadata},
        generation_stage=stage,
        failure_reason=reason,
    )
    if stage != READY_FOR_VERIFICATION_STAGE:
        verification = _local_generation_failure_verification(gated)
        result["verification"] = verification.to_dict()
        return result

    runner = create_local_runner(config)
    verification = _verify_candidate(
        config,
        runner,
        candidate_record,
        provider_name=generation.provider,
        model_name=generation.model,
        candidate_code=sanitized_content,
        kind=label,
    )
    result["verification"] = verification.to_dict()
    return result


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    generation_stage_counts = Counter()
    failure_reason_counts = Counter()
    classification_counts = Counter()
    source_mode_counts = Counter()
    exact_match_count = 0
    rvv_intrinsic_count = 0
    rvv_ready_count = 0
    semantic_pass_count = 0
    semantic_fail_count = 0
    compile_only_valid_count = 0
    compile_only_total = 0
    differential_total = 0
    compile_pass_count = 0
    test_pass_count = 0

    for row in rows:
        generation_stage = str(row.get("generation_stage", ""))
        generation_stage_counts[generation_stage] += 1
        if row.get("failure_reason"):
            failure_reason_counts[str(row["failure_reason"])] += 1
        if row.get("exact_match"):
            exact_match_count += 1
        normalized_response = str(row.get("normalized_response", "") or "")
        if "__riscv_" in normalized_response:
            rvv_intrinsic_count += 1
        if generation_stage == READY_FOR_VERIFICATION_STAGE:
            rvv_ready_count += 1
        semantic_mode = str(row.get("semantic_mode", ""))
        source_mode_counts[semantic_mode] += 1
        verification = dict(row.get("verification", {}))
        classification = str(verification.get("classification", ""))
        classification_counts[classification] += 1
        compile_pass = verification.get("compile_pass")
        test_pass = verification.get("test_pass")
        if compile_pass is True:
            compile_pass_count += 1
        if test_pass is True:
            test_pass_count += 1
        if semantic_mode == "compile_only":
            compile_only_total += 1
            if compile_pass is True:
                compile_only_valid_count += 1
            continue
        differential_total += 1
        if compile_pass is True and test_pass is True:
            semantic_pass_count += 1
        else:
            semantic_fail_count += 1

    return {
        "record_count": len(rows),
        "generation_stage_counts": dict(sorted(generation_stage_counts.items())),
        "failure_reason_counts": dict(sorted(failure_reason_counts.items())),
        "classification_counts": dict(sorted(classification_counts.items())),
        "source_mode_counts": dict(sorted(source_mode_counts.items())),
        "exact_match_count": exact_match_count,
        "exact_match_rate": (exact_match_count / len(rows)) if rows else 0.0,
        "rvv_intrinsic_count": rvv_intrinsic_count,
        "rvv_intrinsic_rate": (rvv_intrinsic_count / len(rows)) if rows else 0.0,
        "rvv_ready_count": rvv_ready_count,
        "rvv_ready_rate": (rvv_ready_count / len(rows)) if rows else 0.0,
        "compile_pass_count": compile_pass_count,
        "compile_pass_rate": (compile_pass_count / len(rows)) if rows else 0.0,
        "test_pass_count": test_pass_count,
        "test_pass_rate": (test_pass_count / len(rows)) if rows else 0.0,
        "semantic_evaluable_count": differential_total,
        "semantic_pass_count": semantic_pass_count,
        "semantic_fail_count": semantic_fail_count,
        "semantic_pass_rate_on_evaluable": (
            semantic_pass_count / differential_total if differential_total else 0.0
        ),
        "semantic_pass_rate_on_all": (
            semantic_pass_count / len(rows) if rows else 0.0
        ),
        "compile_only_count": compile_only_total,
        "compile_only_compile_pass_count": compile_only_valid_count,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cwd = Path.cwd().resolve()
    config = _prepare_local_config(Path(args.config), cwd=cwd)
    kb = load_rvv_api_kb(config)
    dataset_path = Path(args.dataset_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    riscv_cc = _resolve_tool("riscv64-none-linux-gnu-gcc", args.riscv_cc)
    qemu_bin = _resolve_tool("qemu-riscv64", args.qemu_bin)

    provider = None
    if args.source == "model":
        if not args.base_url:
            raise ValueError("--base-url is required when --source=model")
        provider = OpenAICompatibleProvider(
            EndpointConfig(
                name=args.label,
                base_url=args.base_url,
                model=args.served_model_name,
                api_style="openai",
            ),
            RejectedModelConfig(
                temperature=args.temperature,
                top_p=args.top_p,
                timeout_s=args.timeout_s,
                max_retries=args.max_retries,
            ),
        )

    dataset_items = read_jsonl(dataset_path)
    seed_map = _load_seed_map(config)
    rebuilt_sample_ids: list[str] = []
    missing_sample_ids: list[str] = []
    for item in dataset_items:
        sample_id = str(item.get("metadata", {}).get("sample_id", "")).strip()
        if not sample_id or sample_id in seed_map:
            continue
        fallback_seed = _build_fallback_seed(item)
        if fallback_seed is None:
            missing_sample_ids.append(sample_id)
            continue
        seed_map[sample_id] = fallback_seed
        rebuilt_sample_ids.append(sample_id)
    if missing_sample_ids:
        raise KeyError(f"missing sample ids in curated seeds: {missing_sample_ids[:10]}")

    rows: list[dict[str, Any]] = []
    worker_count = max(1, args.parallel_workers)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(
                _evaluate_one,
                item=item,
                seed=seed_map[str(item["metadata"]["sample_id"])],
                config=config,
                kb=kb,
                source=args.source,
                label=args.label,
                provider=provider,
                riscv_cc=riscv_cc,
                qemu_bin=qemu_bin,
                qemu_cpu=args.qemu_cpu,
            )
            for item in dataset_items
        ]
        for future in as_completed(futures):
            rows.append(future.result())

    rows.sort(key=lambda item: item["sample_id"])
    summary = {
        "label": args.label,
        "source": args.source,
        "dataset_path": str(dataset_path),
        "config_path": str(Path(args.config)),
        "riscv_cc": riscv_cc,
        "qemu_bin": qemu_bin,
        "qemu_cpu": args.qemu_cpu,
        "served_model_name": args.served_model_name if args.source == "model" else "",
        "base_url": args.base_url if args.source == "model" else "",
        "temperature": args.temperature if args.source == "model" else None,
        "top_p": args.top_p if args.source == "model" else None,
        "timeout_s": args.timeout_s if args.source == "model" else None,
        "rebuilt_seed_count": len(rebuilt_sample_ids),
        **_summarize(rows),
    }
    write_jsonl_atomic(output_dir / f"{args.label}.records.jsonl", rows)
    write_json_atomic(output_dir / f"{args.label}.summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
