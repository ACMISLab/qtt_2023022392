from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SeedRecord:
    sample_id: str
    seed_code: str
    family: str
    domain: str = "unknown"
    source_origin: str = "local"
    headers: list[str] = field(default_factory=list)
    system: str = ""
    tags: list[str] = field(default_factory=list)
    prompt_context: str = ""
    validation: dict[str, Any] = field(default_factory=dict)
    split: str = "train"
    text_hash: str = ""
    normalized_hash: str = ""
    raw_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SeedRecord":
        return cls(
            sample_id=payload["sample_id"],
            seed_code=payload["seed_code"],
            family=payload.get("family", payload["sample_id"]),
            domain=payload.get("domain", "unknown"),
            source_origin=payload.get("source_origin", "local"),
            headers=list(payload.get("headers", [])),
            system=payload.get("system", ""),
            tags=list(payload.get("tags", [])),
            prompt_context=payload.get("prompt_context", ""),
            validation=dict(payload.get("validation", {})),
            split=payload.get("split", "train"),
            text_hash=payload.get("text_hash", ""),
            normalized_hash=payload.get("normalized_hash", ""),
            raw_path=payload.get("raw_path", ""),
        )


@dataclass
class CodeNetSnippetRecord:
    snippet_id: str
    source_file: str
    language: str
    function_name_guess: str
    loop_kind: str
    snippet_text: str
    text_hash: str = ""
    normalized_hash: str = ""
    line_start: int = 0
    line_end: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CodeNetSnippetRecord":
        return cls(
            snippet_id=payload["snippet_id"],
            source_file=payload["source_file"],
            language=payload["language"],
            function_name_guess=payload.get("function_name_guess", "unknown_fn"),
            loop_kind=payload.get("loop_kind", "for"),
            snippet_text=payload["snippet_text"],
            text_hash=payload.get("text_hash", ""),
            normalized_hash=payload.get("normalized_hash", ""),
            line_start=int(payload.get("line_start", 0)),
            line_end=int(payload.get("line_end", 0)),
        )


@dataclass
class ScalarSeedCandidateRecord:
    candidate_id: str
    snippet_id: str
    variant_id: str
    source_file: str
    language: str
    loop_kind: str
    generation_prompt: str
    family: str
    domain: str
    source_origin: str
    headers: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    prompt_context: str = ""
    seed_code: str = ""
    provider: str = "codex"
    model: str = ""
    status: str = "pending"
    error: str = ""
    quality_flags: dict[str, Any] = field(default_factory=dict)
    review_status: str = "pending"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ScalarSeedCandidateRecord":
        return cls(
            candidate_id=payload["candidate_id"],
            snippet_id=payload["snippet_id"],
            variant_id=payload["variant_id"],
            source_file=payload.get("source_file", ""),
            language=payload.get("language", "c"),
            loop_kind=payload.get("loop_kind", "for"),
            generation_prompt=payload["generation_prompt"],
            family=payload.get("family", payload["snippet_id"]),
            domain=payload.get("domain", "array"),
            source_origin=payload.get("source_origin", "project_codenet_fission"),
            headers=list(payload.get("headers", [])),
            tags=list(payload.get("tags", [])),
            prompt_context=payload.get("prompt_context", ""),
            seed_code=payload.get("seed_code", ""),
            provider=payload.get("provider", "codex"),
            model=payload.get("model", ""),
            status=payload.get("status", "pending"),
            error=payload.get("error", ""),
            quality_flags=dict(payload.get("quality_flags", {})),
            review_status=payload.get("review_status", "pending"),
        )


@dataclass
class GenerationResult:
    provider: str
    model: str
    status: str
    content: str = ""
    error: str = ""
    attempts: int = 0
    duration_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    pool_index: int | None = None
    endpoint_name: str = ""
    generation_stage: str = "pending"
    failure_reason: str = ""
    verification: VerificationResult | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["verification"] = self.verification.to_dict() if self.verification else None
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GenerationResult":
        verification = payload.get("verification")
        return cls(
            provider=payload["provider"],
            model=payload["model"],
            status=payload["status"],
            content=payload.get("content", ""),
            error=payload.get("error", ""),
            attempts=int(payload.get("attempts", 0)),
            duration_s=float(payload.get("duration_s", 0.0)),
            metadata=dict(payload.get("metadata", {})),
            pool_index=payload.get("pool_index"),
            endpoint_name=payload.get("endpoint_name", ""),
            generation_stage=payload.get(
                "generation_stage",
                str(payload.get("metadata", {}).get("failure_stage", "pending")),
            ),
            failure_reason=payload.get(
                "failure_reason",
                str(payload.get("metadata", {}).get("failure_reason", payload.get("error", ""))),
            ),
            verification=VerificationResult.from_dict(verification) if verification else None,
        )


@dataclass
class CandidateRecord:
    sample_id: str
    family: str
    domain: str
    source_origin: str
    split: str
    system: str
    tags: list[str]
    headers: list[str]
    seed_code: str
    prompt: str
    validation: dict[str, Any] = field(default_factory=dict)
    candidate_pool: list[GenerationResult] = field(default_factory=list)
    selection_status: str = "pending"
    selection_policy: str = ""
    chosen_pool_index: int | None = None
    rejected_pool_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["candidate_pool"] = [item.to_dict() for item in self.candidate_pool]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CandidateRecord":
        candidate_pool = payload.get("candidate_pool")
        if candidate_pool is None:
            legacy_pool: list[dict[str, Any]] = []
            chosen = payload.get("chosen")
            if chosen:
                legacy_item = dict(chosen)
                legacy_item.setdefault("pool_index", 0)
                legacy_item.setdefault("endpoint_name", str(legacy_item.get("provider", "")))
                legacy_item.setdefault("generation_stage", "ready_for_verification")
                legacy_item.setdefault("failure_reason", "")
                legacy_pool.append(legacy_item)
            for index, item in enumerate(payload.get("rejected_candidates", []), start=1):
                legacy_item = dict(item)
                legacy_item.setdefault("pool_index", index)
                legacy_item.setdefault("endpoint_name", str(legacy_item.get("provider", "")))
                legacy_item.setdefault("generation_stage", "ready_for_verification")
                legacy_item.setdefault("failure_reason", "")
                legacy_pool.append(legacy_item)
            candidate_pool = legacy_pool
        return cls(
            sample_id=payload["sample_id"],
            family=payload.get("family", payload["sample_id"]),
            domain=payload.get("domain", "unknown"),
            source_origin=payload.get("source_origin", "local"),
            split=payload.get("split", "train"),
            system=payload.get("system", ""),
            tags=list(payload.get("tags", [])),
            headers=list(payload.get("headers", [])),
            seed_code=payload["seed_code"],
            prompt=payload["prompt"],
            validation=dict(payload.get("validation", {})),
            candidate_pool=[
                GenerationResult.from_dict(item) for item in list(candidate_pool or [])
            ],
            selection_status=payload.get("selection_status", "pending"),
            selection_policy=payload.get("selection_policy", ""),
            chosen_pool_index=payload.get("chosen_pool_index"),
            rejected_pool_index=payload.get("rejected_pool_index"),
        )

    def get_candidate(self, pool_index: int | None) -> GenerationResult | None:
        if pool_index is None:
            return None
        for candidate in self.sorted_candidate_pool():
            if candidate.pool_index == pool_index:
                return candidate
        return None

    def sorted_candidate_pool(self) -> list[GenerationResult]:
        return sorted(
            self.candidate_pool,
            key=lambda item: (item.pool_index is None, item.pool_index if item.pool_index is not None else 0),
        )


@dataclass
class VerificationResult:
    provider: str
    model: str
    status: str
    compile_pass: bool = False
    test_pass: bool | None = None
    benchmark_pass: bool | None = None
    benchmark_cycles: int | None = None
    classification: str = "unverified"
    stdout: str = ""
    stderr: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "VerificationResult":
        return cls(
            provider=payload["provider"],
            model=payload["model"],
            status=payload["status"],
            compile_pass=bool(payload.get("compile_pass", False)),
            test_pass=payload.get("test_pass"),
            benchmark_pass=payload.get("benchmark_pass"),
            benchmark_cycles=payload.get("benchmark_cycles"),
            classification=payload.get("classification", "unverified"),
            stdout=payload.get("stdout", ""),
            stderr=payload.get("stderr", ""),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass
class VerifiedPairRecord:
    sample_id: str
    split: str
    family: str
    domain: str
    source_origin: str
    prompt: str
    chosen: str
    rejected: str
    chosen_model: str
    rejected_model: str
    rejected_error_type: str
    system: str = ""
    tags: list[str] = field(default_factory=list)
    seed_code: str = ""
    headers: list[str] = field(default_factory=list)
    validation_template_id: str = ""
    validation_tier: str = "compile_only"
    chosen_pool_index: int | None = None
    rejected_pool_index: int | None = None
    candidate_pool_size: int = 0
    selection_policy: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    chosen_verification: VerificationResult | None = None
    rejected_verification: VerificationResult | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["chosen_verification"] = (
            self.chosen_verification.to_dict() if self.chosen_verification else None
        )
        payload["rejected_verification"] = (
            self.rejected_verification.to_dict() if self.rejected_verification else None
        )
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "VerifiedPairRecord":
        chosen_verification = payload.get("chosen_verification")
        rejected_verification = payload.get("rejected_verification")
        return cls(
            sample_id=payload["sample_id"],
            split=payload.get("split", "train"),
            family=payload.get("family", payload["sample_id"]),
            domain=payload.get("domain", "unknown"),
            source_origin=payload.get("source_origin", "local"),
            prompt=payload["prompt"],
            chosen=payload["chosen"],
            rejected=payload["rejected"],
            chosen_model=payload["chosen_model"],
            rejected_model=payload["rejected_model"],
            rejected_error_type=payload["rejected_error_type"],
            system=payload.get("system", ""),
            tags=list(payload.get("tags", [])),
            seed_code=payload.get("seed_code", ""),
            headers=list(payload.get("headers", [])),
            validation_template_id=payload.get("validation_template_id", ""),
            validation_tier=payload.get("validation_tier", "compile_only"),
            chosen_pool_index=payload.get("chosen_pool_index"),
            rejected_pool_index=payload.get("rejected_pool_index"),
            candidate_pool_size=int(payload.get("candidate_pool_size", 0)),
            selection_policy=payload.get("selection_policy", ""),
            metadata=dict(payload.get("metadata", {})),
            chosen_verification=(
                VerificationResult.from_dict(chosen_verification) if chosen_verification else None
            ),
            rejected_verification=(
                VerificationResult.from_dict(rejected_verification) if rejected_verification else None
            ),
        )


@dataclass
class TeacherRewriteRecord:
    sample_id: str
    split: str
    family: str
    domain: str
    source_origin: str
    system: str = ""
    tags: list[str] = field(default_factory=list)
    seed_code: str = ""
    headers: list[str] = field(default_factory=list)
    validation: dict[str, Any] = field(default_factory=dict)
    profile_bucket: str = "vec1d_int"
    is_strided: bool = False
    recipe_id: str = ""
    prompt: str = ""
    response: str = ""
    provider: str = ""
    model: str = ""
    structural_fingerprint: str = ""
    rvv_symbols: list[str] = field(default_factory=list)
    unknown_rvv_symbols: list[str] = field(default_factory=list)
    static_gate_status: str = "pending"
    static_gate_reason: str = ""
    compile_verification: VerificationResult | None = None
    differential_verification: VerificationResult | None = None
    benchmark_audit_verification: VerificationResult | None = None
    rewrite_quality_tier: str = "pending"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["compile_verification"] = (
            self.compile_verification.to_dict() if self.compile_verification else None
        )
        payload["differential_verification"] = (
            self.differential_verification.to_dict() if self.differential_verification else None
        )
        payload["benchmark_audit_verification"] = (
            self.benchmark_audit_verification.to_dict() if self.benchmark_audit_verification else None
        )
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TeacherRewriteRecord":
        compile_verification = payload.get("compile_verification")
        differential_verification = payload.get("differential_verification")
        benchmark_audit_verification = payload.get("benchmark_audit_verification")
        return cls(
            sample_id=payload["sample_id"],
            split=payload.get("split", "train"),
            family=payload.get("family", payload["sample_id"]),
            domain=payload.get("domain", "unknown"),
            source_origin=payload.get("source_origin", "local"),
            system=payload.get("system", ""),
            tags=list(payload.get("tags", [])),
            seed_code=payload.get("seed_code", ""),
            headers=list(payload.get("headers", [])),
            validation=dict(payload.get("validation", {})),
            profile_bucket=payload.get("profile_bucket", "vec1d_int"),
            is_strided=bool(payload.get("is_strided", False)),
            recipe_id=payload.get("recipe_id", ""),
            prompt=payload.get("prompt", ""),
            response=payload.get("response", ""),
            provider=payload.get("provider", ""),
            model=payload.get("model", ""),
            structural_fingerprint=payload.get("structural_fingerprint", ""),
            rvv_symbols=list(payload.get("rvv_symbols", [])),
            unknown_rvv_symbols=list(payload.get("unknown_rvv_symbols", [])),
            static_gate_status=payload.get("static_gate_status", "pending"),
            static_gate_reason=payload.get("static_gate_reason", ""),
            compile_verification=(
                VerificationResult.from_dict(compile_verification) if compile_verification else None
            ),
            differential_verification=(
                VerificationResult.from_dict(differential_verification)
                if differential_verification
                else None
            ),
            benchmark_audit_verification=(
                VerificationResult.from_dict(benchmark_audit_verification)
                if benchmark_audit_verification
                else None
            ),
            rewrite_quality_tier=payload.get("rewrite_quality_tier", "pending"),
            metadata=dict(payload.get("metadata", {})),
        )
