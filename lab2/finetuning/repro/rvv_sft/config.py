from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rvv_sft.io_utils import ensure_within_root, read_json, resolve_workspace_path


@dataclass
class PathsConfig:
    raw_seed_dir: Path
    curated_seed_manifest: Path
    duplicate_seed_manifest: Path
    codenet_source_dir: Path
    codenet_snippet_manifest: Path
    scalar_seed_candidate_manifest: Path
    promoted_seed_manifest: Path
    candidate_manifest: Path
    verified_manifest: Path
    selected_pair_manifest: Path
    final_dataset_path: Path
    final_manifest_path: Path
    stats_report_path: Path
    log_dir: Path
    artifact_dir: Path


@dataclass
class SeedsConfig:
    blacklist_sample_ids: set[str] = field(default_factory=set)
    blacklist_families: set[str] = field(default_factory=set)
    val_ratio: float = 0.1
    test_ratio: float = 0.05
    default_headers: list[str] = field(default_factory=list)
    raw_subdir: str = "all"


@dataclass
class CodeNetConfig:
    extensions: list[str] = field(default_factory=lambda: [".c", ".cc", ".cpp", ".cxx"])
    exclude_path_substrings: list[str] = field(
        default_factory=lambda: ["test", "tests", "vendor", "third_party"]
    )
    required_source_patterns: list[str] = field(default_factory=list)
    required_snippet_patterns: list[str] = field(default_factory=list)
    dedup_against_manifests: list[Path] = field(default_factory=list)
    max_files: int = 0
    max_loops_per_function: int = 4
    context_before_lines: int = 3
    context_after_lines: int = 2
    min_nonempty_lines: int = 4
    max_nonempty_lines: int = 60
    max_total_lines: int = 0
    max_loop_nesting_depth: int = 0


@dataclass
class CodexConfig:
    binary: str = "codex"
    model: str = "gpt-5.3-codex"
    sandbox: str = "danger-full-access"
    timeout_s: int = 120
    max_retries: int = 2
    compile_feedback_retries: int = 0
    compile_feedback_error_chars: int = 4000
    extra_args: list[str] = field(default_factory=list)


@dataclass
class EndpointConfig:
    name: str
    base_url: str
    model: str
    api_style: str = "openai"


@dataclass
class RejectedModelConfig:
    temperature: float = 1.5
    top_p: float = 1.0
    max_completion_tokens: int = 2048
    timeout_s: int = 120
    max_retries: int = 2
    samples_per_seed: int = 1
    pool_size: int = 8
    max_pool_size: int = 0
    compile_gate_enabled: bool = False
    compile_feedback_retries: int = 0
    compile_feedback_error_chars: int = 4000
    minimum_compile_pass_candidates: int = 0
    minimum_hard_negative_candidates: int = 0
    allow_template_single_compile_pass: bool = False
    enable_template_fallback: bool = True
    parallel_workers: int = 1
    max_inflight_per_endpoint: int = 1
    endpoints: list[EndpointConfig] = field(default_factory=list)


@dataclass
class GroundingConfig:
    rvv_kb_path: Path
    max_prototypes_per_prompt: int = 12
    max_examples_per_prompt: int = 2
    enable_symbol_validation: bool = True
    enable_ast_autofix: bool = True


@dataclass
class ScalarSeedGenerationConfig:
    per_snippet: int = 2
    parallel_workers: int = 1
    prompt_version: str = "codenet_fission_v1"
    required_type_profile: str = "any"
    max_similarity: float = 0.8
    max_function_nonempty_lines: int = 0
    max_function_loop_count: int = 0
    max_function_if_count: int = 0
    max_function_parameter_count: int = 0
    forbid_local_array_declarations: bool = False
    syntax_check_cc: str = "gcc"
    syntax_check_args: list[str] = field(default_factory=list)
    syntax_check_timeout_s: int = 15
    syntax_check_headers: list[str] = field(
        default_factory=lambda: ["<stddef.h>", "<stdint.h>", "<stdbool.h>", "<math.h>"]
    )


@dataclass
class RemoteConfig:
    host: str = ""
    port: int = 22
    user: str = "root"
    password_env: str = "RVV_SSH_PASSWORD"
    remote_base_dir: str = "/remote-home/qtt/rvv_sft_remote_work"
    connect_timeout_s: int = 30
    max_retries: int = 3
    retry_delay_s: int = 5
    compile_timeout_s: int = 300
    test_timeout_s: int = 15
    benchmark_timeout_s: int = 120
    kill_grace_s: int = 5
    march: str = "-march=rv64imafdcv_zfh_zvfh"
    mabi: str = "-mabi=lp64d"
    compile_command_template: str = (
        "gcc -O3 {march} {mabi} -lm -c {candidate_path} -o {object_path}"
    )
    test_command_template: str = ""
    benchmark_command_template: str = ""
    keep_remote_sessions: bool = True
    parallel_workers: int = 1


@dataclass
class QualityConfig:
    preferred_error_order: list[str] = field(
        default_factory=lambda: [
            "hallucinated_intrinsic",
            "compile_error",
            "semantic_bug",
            "perf_regression",
        ]
    )
    perf_regression_ratio: float = 1.05
    min_rejected_per_seed: int = 1
    min_domain_counts: dict[str, int] = field(default_factory=dict)
    minimum_validation_tier: str = "differential"
    min_final_record_count: int = 0


@dataclass
class ProjectConfig:
    root_dir: Path
    paths: PathsConfig
    seeds: SeedsConfig = field(default_factory=SeedsConfig)
    codenet: CodeNetConfig = field(default_factory=CodeNetConfig)
    codex: CodexConfig = field(default_factory=CodexConfig)
    candidate_pool: RejectedModelConfig = field(default_factory=RejectedModelConfig)
    rejected: RejectedModelConfig = field(default_factory=RejectedModelConfig)
    grounding: GroundingConfig | None = None
    scalar_seed_generation: ScalarSeedGenerationConfig = field(
        default_factory=ScalarSeedGenerationConfig
    )
    remote: RemoteConfig = field(default_factory=RemoteConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)


def _build_paths(root_dir: Path, payload: dict[str, Any]) -> PathsConfig:
    defaults = {
        "raw_seed_dir": "data/seeds/raw",
        "curated_seed_manifest": "data/seeds/curated/curated_seeds.jsonl",
        "duplicate_seed_manifest": "data/seeds/dedup/duplicate_seeds.jsonl",
        "codenet_source_dir": "data/external/project_codenet",
        "codenet_snippet_manifest": "data/seeds/intermediate/codenet_snippets.jsonl",
        "scalar_seed_candidate_manifest": "data/seeds/intermediate/scalar_seed_candidates.jsonl",
        "promoted_seed_manifest": "data/seeds/raw/codenet_generated_seeds.jsonl",
        "candidate_manifest": "data/generated/paired/candidates.jsonl",
        "verified_manifest": "data/validation/verified_pairs.jsonl",
        "selected_pair_manifest": "data/generated/paired/selected_pairs.jsonl",
        "final_dataset_path": "data/final/train_dpo.jsonl",
        "final_manifest_path": "data/final/train_manifest.jsonl",
        "stats_report_path": "artifacts/dataset_stats.json",
        "log_dir": "logs",
        "artifact_dir": "artifacts",
    }
    resolved = {}
    for key, default in defaults.items():
        resolved[key] = resolve_workspace_path(root_dir, payload.get(key, default))
    return PathsConfig(**resolved)


def load_config(path: str | Path, cwd: Path | None = None) -> ProjectConfig:
    cwd = (cwd or Path.cwd()).resolve()
    raw_payload = read_json(Path(path))
    root_dir = Path(raw_payload.get("workspace_root", cwd))
    if not root_dir.is_absolute():
        root_dir = (cwd / root_dir).resolve()
    ensure_within_root(root_dir, root_dir)

    paths = _build_paths(root_dir, raw_payload.get("paths", {}))

    seeds_payload = raw_payload.get("seeds", {})
    seeds = SeedsConfig(
        blacklist_sample_ids=set(seeds_payload.get("blacklist_sample_ids", [])),
        blacklist_families=set(seeds_payload.get("blacklist_families", [])),
        val_ratio=float(seeds_payload.get("val_ratio", 0.1)),
        test_ratio=float(seeds_payload.get("test_ratio", 0.05)),
        default_headers=list(seeds_payload.get("default_headers", [])),
        raw_subdir=str(seeds_payload.get("raw_subdir", "all")),
    )

    codenet_payload = raw_payload.get("codenet", {})
    codenet = CodeNetConfig(
        extensions=list(codenet_payload.get("extensions", [".c", ".cc", ".cpp", ".cxx"])),
        exclude_path_substrings=list(
            codenet_payload.get(
                "exclude_path_substrings",
                ["test", "tests", "vendor", "third_party"],
            )
        ),
        required_source_patterns=list(codenet_payload.get("required_source_patterns", [])),
        required_snippet_patterns=list(codenet_payload.get("required_snippet_patterns", [])),
        dedup_against_manifests=[
            resolve_workspace_path(root_dir, item)
            for item in codenet_payload.get("dedup_against_manifests", [])
        ],
        max_files=int(codenet_payload.get("max_files", 0)),
        max_loops_per_function=int(codenet_payload.get("max_loops_per_function", 4)),
        context_before_lines=int(codenet_payload.get("context_before_lines", 3)),
        context_after_lines=int(codenet_payload.get("context_after_lines", 2)),
        min_nonempty_lines=int(codenet_payload.get("min_nonempty_lines", 4)),
        max_nonempty_lines=int(codenet_payload.get("max_nonempty_lines", 60)),
        max_total_lines=int(codenet_payload.get("max_total_lines", 0)),
        max_loop_nesting_depth=int(codenet_payload.get("max_loop_nesting_depth", 0)),
    )

    codex_payload = raw_payload.get("models", {}).get("codex", {})
    codex = CodexConfig(
        binary=codex_payload.get("binary", "codex"),
        model=codex_payload.get("model", "gpt-5.3-codex"),
        sandbox=codex_payload.get("sandbox", "danger-full-access"),
        timeout_s=int(codex_payload.get("timeout_s", 120)),
        max_retries=int(codex_payload.get("max_retries", 2)),
        compile_feedback_retries=int(codex_payload.get("compile_feedback_retries", 0)),
        compile_feedback_error_chars=int(codex_payload.get("compile_feedback_error_chars", 4000)),
        extra_args=list(codex_payload.get("extra_args", [])),
    )

    rejected_payload = raw_payload.get("models", {}).get("rejected", {})
    endpoints = [
        EndpointConfig(
            name=item["name"],
            base_url=item["base_url"],
            model=item["model"],
            api_style=item.get("api_style", "openai"),
        )
        for item in rejected_payload.get("endpoints", [])
    ]
    rejected = RejectedModelConfig(
        temperature=float(rejected_payload.get("temperature", 1.5)),
        top_p=float(rejected_payload.get("top_p", 1.0)),
        max_completion_tokens=int(rejected_payload.get("max_completion_tokens", 2048)),
        timeout_s=int(rejected_payload.get("timeout_s", 120)),
        max_retries=int(rejected_payload.get("max_retries", 2)),
        samples_per_seed=int(rejected_payload.get("samples_per_seed", 1)),
        pool_size=int(rejected_payload.get("pool_size", 8)),
        max_pool_size=int(rejected_payload.get("max_pool_size", 0)),
        compile_gate_enabled=bool(rejected_payload.get("compile_gate_enabled", False)),
        compile_feedback_retries=int(rejected_payload.get("compile_feedback_retries", 0)),
        compile_feedback_error_chars=int(
            rejected_payload.get("compile_feedback_error_chars", 4000)
        ),
        minimum_compile_pass_candidates=int(
            rejected_payload.get("minimum_compile_pass_candidates", 0)
        ),
        minimum_hard_negative_candidates=int(
            rejected_payload.get("minimum_hard_negative_candidates", 0)
        ),
        allow_template_single_compile_pass=bool(
            rejected_payload.get("allow_template_single_compile_pass", False)
        ),
        enable_template_fallback=bool(rejected_payload.get("enable_template_fallback", True)),
        parallel_workers=int(rejected_payload.get("parallel_workers", 1)),
        max_inflight_per_endpoint=int(
            rejected_payload.get("max_inflight_per_endpoint", 1)
        ),
        endpoints=endpoints,
    )

    candidate_pool_payload = raw_payload.get("models", {}).get("candidate_pool")
    candidate_pool_source = candidate_pool_payload if candidate_pool_payload is not None else rejected_payload
    candidate_pool_endpoints = [
        EndpointConfig(
            name=item["name"],
            base_url=item["base_url"],
            model=item["model"],
            api_style=item.get("api_style", "openai"),
        )
        for item in candidate_pool_source.get("endpoints", [])
    ]
    candidate_pool = RejectedModelConfig(
        temperature=float(candidate_pool_source.get("temperature", 1.5)),
        top_p=float(candidate_pool_source.get("top_p", 1.0)),
        max_completion_tokens=int(
            candidate_pool_source.get("max_completion_tokens", 2048)
        ),
        timeout_s=int(candidate_pool_source.get("timeout_s", 120)),
        max_retries=int(candidate_pool_source.get("max_retries", 2)),
        samples_per_seed=int(candidate_pool_source.get("samples_per_seed", 1)),
        pool_size=int(candidate_pool_source.get("pool_size", 8)),
        max_pool_size=int(candidate_pool_source.get("max_pool_size", 0)),
        compile_gate_enabled=bool(candidate_pool_source.get("compile_gate_enabled", False)),
        compile_feedback_retries=int(candidate_pool_source.get("compile_feedback_retries", 0)),
        compile_feedback_error_chars=int(
            candidate_pool_source.get("compile_feedback_error_chars", 4000)
        ),
        minimum_compile_pass_candidates=int(
            candidate_pool_source.get("minimum_compile_pass_candidates", 0)
        ),
        minimum_hard_negative_candidates=int(
            candidate_pool_source.get("minimum_hard_negative_candidates", 0)
        ),
        allow_template_single_compile_pass=bool(
            candidate_pool_source.get("allow_template_single_compile_pass", False)
        ),
        enable_template_fallback=bool(
            candidate_pool_source.get("enable_template_fallback", True)
        ),
        parallel_workers=int(candidate_pool_source.get("parallel_workers", 1)),
        max_inflight_per_endpoint=int(
            candidate_pool_source.get("max_inflight_per_endpoint", 1)
        ),
        endpoints=candidate_pool_endpoints,
    )

    grounding_payload = raw_payload.get("grounding", {})
    grounding = GroundingConfig(
        rvv_kb_path=resolve_workspace_path(
            root_dir,
            grounding_payload.get("rvv_kb_path", "data/rvv_api_kb/current.json"),
        ),
        max_prototypes_per_prompt=int(grounding_payload.get("max_prototypes_per_prompt", 12)),
        max_examples_per_prompt=int(grounding_payload.get("max_examples_per_prompt", 2)),
        enable_symbol_validation=bool(grounding_payload.get("enable_symbol_validation", True)),
        enable_ast_autofix=bool(grounding_payload.get("enable_ast_autofix", True)),
    )

    scalar_seed_payload = raw_payload.get("scalar_seed_generation", {})
    scalar_seed_generation = ScalarSeedGenerationConfig(
        per_snippet=int(scalar_seed_payload.get("per_snippet", 2)),
        parallel_workers=int(scalar_seed_payload.get("parallel_workers", 1)),
        prompt_version=scalar_seed_payload.get("prompt_version", "codenet_fission_v1"),
        required_type_profile=str(scalar_seed_payload.get("required_type_profile", "any")),
        max_similarity=float(scalar_seed_payload.get("max_similarity", 0.8)),
        max_function_nonempty_lines=int(
            scalar_seed_payload.get("max_function_nonempty_lines", 0)
        ),
        max_function_loop_count=int(scalar_seed_payload.get("max_function_loop_count", 0)),
        max_function_if_count=int(scalar_seed_payload.get("max_function_if_count", 0)),
        max_function_parameter_count=int(
            scalar_seed_payload.get("max_function_parameter_count", 0)
        ),
        forbid_local_array_declarations=bool(
            scalar_seed_payload.get("forbid_local_array_declarations", False)
        ),
        syntax_check_cc=scalar_seed_payload.get("syntax_check_cc", "gcc"),
        syntax_check_args=list(scalar_seed_payload.get("syntax_check_args", [])),
        syntax_check_timeout_s=int(scalar_seed_payload.get("syntax_check_timeout_s", 15)),
        syntax_check_headers=list(
            scalar_seed_payload.get(
                "syntax_check_headers",
                ["<stddef.h>", "<stdint.h>", "<stdbool.h>", "<math.h>"],
            )
        ),
    )

    remote_payload = raw_payload.get("remote", {})
    remote = RemoteConfig(
        host=remote_payload.get("host", ""),
        port=int(remote_payload.get("port", 22)),
        user=remote_payload.get("user", "root"),
        password_env=remote_payload.get("password_env", "RVV_SSH_PASSWORD"),
        remote_base_dir=remote_payload.get(
            "remote_base_dir", "/remote-home/qtt/rvv_sft_remote_work"
        ),
        connect_timeout_s=int(remote_payload.get("connect_timeout_s", 30)),
        max_retries=int(remote_payload.get("max_retries", 3)),
        retry_delay_s=int(remote_payload.get("retry_delay_s", 5)),
        compile_timeout_s=int(remote_payload.get("compile_timeout_s", 300)),
        test_timeout_s=int(remote_payload.get("test_timeout_s", 15)),
        benchmark_timeout_s=int(remote_payload.get("benchmark_timeout_s", 120)),
        kill_grace_s=int(remote_payload.get("kill_grace_s", 5)),
        march=remote_payload.get("march", "-march=rv64imafdcv_zfh_zvfh"),
        mabi=remote_payload.get("mabi", "-mabi=lp64d"),
        compile_command_template=remote_payload.get(
            "compile_command_template",
            "gcc -O3 {march} {mabi} -lm -c {candidate_path} -o {object_path}",
        ),
        test_command_template=remote_payload.get("test_command_template", ""),
        benchmark_command_template=remote_payload.get("benchmark_command_template", ""),
        keep_remote_sessions=bool(remote_payload.get("keep_remote_sessions", True)),
        parallel_workers=int(remote_payload.get("parallel_workers", 1)),
    )

    quality_payload = raw_payload.get("quality", {})
    quality = QualityConfig(
        preferred_error_order=list(
            quality_payload.get(
                "preferred_error_order",
                [
                    "hallucinated_intrinsic",
                    "compile_error",
                    "semantic_bug",
                    "perf_regression",
                ],
            )
        ),
        perf_regression_ratio=float(quality_payload.get("perf_regression_ratio", 1.05)),
        min_rejected_per_seed=int(quality_payload.get("min_rejected_per_seed", 1)),
        min_domain_counts=dict(quality_payload.get("min_domain_counts", {})),
        minimum_validation_tier=quality_payload.get(
            "minimum_validation_tier", "differential"
        ),
        min_final_record_count=int(quality_payload.get("min_final_record_count", 0)),
    )

    return ProjectConfig(
        root_dir=root_dir,
        paths=paths,
        seeds=seeds,
        codenet=codenet,
        codex=codex,
        candidate_pool=candidate_pool,
        rejected=rejected,
        grounding=grounding,
        scalar_seed_generation=scalar_seed_generation,
        remote=remote,
        quality=quality,
    )
