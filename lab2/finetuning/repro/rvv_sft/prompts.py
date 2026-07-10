from __future__ import annotations

import re

from rvv_sft.models import CodeNetSnippetRecord, SeedRecord
from rvv_sft.validation_templates import parse_function_signature


SIMPLE_SCALAR_VARIANT_FOCUS = [
    (
        "simple_seed",
        "优先生成单主循环、少参数、少分支、少临时变量的简单标量 C 函数。",
    ),
]

SCALAR_VARIANT_FOCUS = [
    (
        "variant_a",
        "优先构造一维数组、归约、步长访存或条件更新风格的标量 C 函数。",
    ),
    (
        "variant_b",
        "优先构造二维数组、矩阵计算、邻域累加或块状访问风格的标量 C 函数。",
    ),
]

PROMPT_PROFILE_GUIDANCE = {
    "vec1d_int": (
        "Prefer a vector main loop over contiguous 1D integer data.",
        "Use integer load/store/arithmetic intrinsics and keep scalar work only for setup, tails, or reductions.",
    ),
    "vec1d_fp": (
        "Prefer a vector main loop over contiguous 1D floating-point data.",
        "Use floating-point RVV intrinsics and keep accumulation/order-sensitive logic semantically identical to the scalar function.",
    ),
    "mat2d_int": (
        "Treat matrices as row-major buffers and vectorize the innermost contiguous dimension first.",
        "Preserve row stride/indexing exactly; do not collapse dimensions or rewrite the algorithm into a different traversal order.",
    ),
    "mat2d_fp": (
        "Treat matrices as row-major floating-point buffers and vectorize the innermost contiguous dimension first.",
        "Preserve row stride/indexing and floating-point semantics; do not replace the kernel with a different mathematical formulation.",
    ),
    "stride_or_mixed_mutation": (
        "This function has strided access or multiple mutable side effects.",
        "Keep the scalar control flow semantics, vectorize only the safe data path, and make sure every mutated buffer matches the scalar result exactly.",
    ),
}

PROMPT_PROFILE_INTRINSIC_WHITELIST = {
    "vec1d_int": (
        "__riscv_vsetvl_e32m1",
        "__riscv_vle32_v_i32m1",
        "__riscv_vse32_v_i32m1",
        "__riscv_vadd_vv_i32m1",
        "__riscv_vadd_vx_i32m1",
        "__riscv_vsub_vv_i32m1",
        "__riscv_vmul_vv_i32m1",
        "__riscv_vmin_vv_i32m1",
        "__riscv_vmax_vv_i32m1",
        "__riscv_vmv_v_x_i32m1",
        "__riscv_vmseq_vx_i32m1_b32",
        "__riscv_vmslt_vx_i32m1_b32",
        "__riscv_vmslt_vv_i32m1_b32",
        "__riscv_vmerge_vvm_i32m1",
        "__riscv_vredsum_vs_i32m1_i32m1",
        "__riscv_vredmax_vs_i32m1_i32m1",
        "__riscv_vredmin_vs_i32m1_i32m1",
        "__riscv_vmv_x",
        "__riscv_vand_vv_i32m1",
        "__riscv_vxor_vv_i32m1",
    ),
    "vec1d_fp": (
        "__riscv_vsetvl_e32m1",
        "__riscv_vle32_v_f32m1",
        "__riscv_vse32_v_f32m1",
        "__riscv_vfadd_vv_f32m1",
        "__riscv_vfadd_vf_f32m1",
        "__riscv_vfsub_vv_f32m1",
        "__riscv_vfmul_vf_f32m1",
        "__riscv_vfmul_vv_f32m1",
        "__riscv_vfmin_vv_f32m1",
        "__riscv_vfmax_vv_f32m1",
        "__riscv_vfmacc_vf_f32m1",
        "__riscv_vmflt_vv_f32m1_b32",
        "__riscv_vmfle_vv_f32m1_b32",
        "__riscv_vmerge_vvm_f32m1",
        "__riscv_vfmv_v_f_f32m1",
        "__riscv_vfredusum_vs_f32m1_f32m1",
        "__riscv_vfredmax_vs_f32m1_f32m1",
        "__riscv_vfredmin_vs_f32m1_f32m1",
        "__riscv_vfmv_f",
    ),
    "mat2d_int": (
        "__riscv_vsetvl_e32m1",
        "__riscv_vle32_v_i32m1",
        "__riscv_vse32_v_i32m1",
        "__riscv_vadd_vv_i32m1",
        "__riscv_vsub_vv_i32m1",
        "__riscv_vmul_vv_i32m1",
        "__riscv_vmul_vx_i32m1",
        "__riscv_vmin_vv_i32m1",
        "__riscv_vmax_vv_i32m1",
        "__riscv_vmv_v_x_i32m1",
        "__riscv_vmseq_vx_i32m1_b32",
        "__riscv_vmslt_vx_i32m1_b32",
        "__riscv_vmerge_vvm_i32m1",
        "__riscv_vredsum_vs_i32m1_i32m1",
        "__riscv_vredmax_vs_i32m1_i32m1",
        "__riscv_vmv_x",
    ),
    "mat2d_fp": (
        "__riscv_vsetvl_e32m1",
        "__riscv_vle32_v_f32m1",
        "__riscv_vse32_v_f32m1",
        "__riscv_vfadd_vv_f32m1",
        "__riscv_vfsub_vv_f32m1",
        "__riscv_vfmul_vv_f32m1",
        "__riscv_vfmul_vf_f32m1",
        "__riscv_vfmin_vv_f32m1",
        "__riscv_vfmax_vv_f32m1",
        "__riscv_vfmacc_vf_f32m1",
        "__riscv_vmflt_vv_f32m1_b32",
        "__riscv_vmerge_vvm_f32m1",
        "__riscv_vfmv_v_f_f32m1",
        "__riscv_vfredusum_vs_f32m1_f32m1",
        "__riscv_vfredmax_vs_f32m1_f32m1",
        "__riscv_vfmv_f",
    ),
    "stride_or_mixed_mutation": (
        "__riscv_vsetvl_e32m1",
        "__riscv_vlse32_v_i32m1",
        "__riscv_vsse32_v_i32m1",
        "__riscv_vle32_v_i32m1",
        "__riscv_vse32_v_i32m1",
        "__riscv_vmv_v_x_i32m1",
        "__riscv_vadd_vv_i32m1",
        "__riscv_vadd_vx_i32m1",
        "__riscv_vsub_vv_i32m1",
        "__riscv_vsub_vx_i32m1",
        "__riscv_vmul_vv_i32m1",
        "__riscv_vmin_vv_i32m1",
        "__riscv_vmax_vv_i32m1",
        "__riscv_vand_vv_i32m1",
        "__riscv_vxor_vv_i32m1",
        "__riscv_vmseq_vx_i32m1_b32",
        "__riscv_vmslt_vx_i32m1_b32",
        "__riscv_vmsgt_vx_i32m1_b32",
        "__riscv_vmsge_vx_i32m1_b32",
        "__riscv_vmerge_vxm_i32m1",
        "__riscv_vmerge_vvm_i32m1",
        "__riscv_vcpop_m_b32",
        "__riscv_vredsum_vs_i32m1_i32m1",
        "__riscv_vredmax_vs_i32m1_i32m1",
        "__riscv_vredmin_vs_i32m1_i32m1",
        "__riscv_vmv_x",
        "__riscv_vle32_v_f32m1",
        "__riscv_vse32_v_f32m1",
        "__riscv_vfadd_vv_f32m1",
        "__riscv_vfsub_vv_f32m1",
        "__riscv_vfmul_vv_f32m1",
        "__riscv_vfmacc_vf_f32m1",
        "__riscv_vmflt_vv_f32m1_b32",
        "__riscv_vmerge_vvm_f32m1",
        "__riscv_vfmv_v_f_f32m1",
        "__riscv_vfmv_f",
        "__riscv_vslidedown_vx_i32m1",
    ),
}

FORBIDDEN_RVV_SYMBOLS = (
    "__riscv_float_block_t",
    "__riscv_vector_t",
    "vector_add",
    "vector_sub",
    "vector_and",
    "vector_or",
    "vzero",
    "vone",
)

RVV_COOKBOOK_LINES = (
    "Keep the rewrite as one function only; do not add static helpers, inline helpers, macros, typedefs, or extra wrapper functions.",
    "Preserve the exact function name, return type, parameter types, pointer qualifiers, array ranks, and parameter order from the scalar function.",
    "Assume GCC 14 <riscv_vector.h> is available from the surrounding compilation unit and use only exact __riscv_* intrinsic spellings.",
    "The first non-empty line of the response must be the exact target function signature; do not put comments, #define, typedef, prose, or labels before it.",
    "Open the function body immediately after the exact signature and keep all logic inside that one function.",
    "Use a minimal RVV main loop pattern: size_t vl = __riscv_vsetvl_e32m1(...); load with __riscv_vle*_*, compute with official RVV ops, then store with __riscv_vse*_*, while keeping scalar tails or boundary code simple.",
    "The dominant throughput loop must itself be an RVV intrinsic loop; do not keep the original scalar main loop as the primary implementation and add a decorative RVV call elsewhere.",
    "The core loop must perform real RVV load/compute/store or reduction work with __riscv_* intrinsics; setup-only RVV code or dead RVV code is not a valid optimization.",
    "Prefer unmasked contiguous load/store and straight-line vector arithmetic first; only use masked intrinsics when the scalar boundary logic cannot be expressed safely with scalar cleanup.",
    "For integer kernels, prefer __riscv_vle32_v_i32m1 / __riscv_vse32_v_i32m1 with __riscv_vadd_vv_i32m1, __riscv_vadd_vx_i32m1, __riscv_vmul_vx_i32m1, and __riscv_vredsum_vs_i32m1_i32m1 as needed.",
    "For float kernels, prefer __riscv_vle32_v_f32m1 / __riscv_vse32_v_f32m1 with __riscv_vfadd_vv_f32m1, __riscv_vfadd_vf_f32m1, __riscv_vfmul_vf_f32m1, and __riscv_vfredusum_vs_f32m1_f32m1 as needed.",
    "If the function uses long long or int64_t data, prefer vint64m1_t with __riscv_vsetvl_e64m1 / __riscv_vle64_v_i64m1 / __riscv_vse64_v_i64m1 instead of inventing pseudo 64-bit APIs.",
    "Do not replace int with size_t or ptrdiff_t, do not switch to C++, and do not invent pseudo RVV APIs, pseudo types, pseudo constants, placeholder code, or unfinished expressions.",
)

FLOAT_BASE_TYPES = {"float", "double", "_Float16"}
INT64_BASE_TYPES = {"long long", "unsigned long long", "int64_t", "uint64_t"}
STRIDE_NAME_RE = re.compile(r"\b(stride|step|pitch|ld|lda|ldb|ldc|inc)\b")
STRIDE_USE_RE = re.compile(
    r"(?:\b[a-zA-Z_]\w*\s*\[\s*[^\]]*\b(stride|step|pitch|ld|lda|ldb|ldc|inc)\b[^\]]*\])|"
    r"(?:\*\s*(stride|step|pitch|ld|lda|ldb|ldc|inc)\b)"
)


def _seed_signature(seed: SeedRecord):
    return parse_function_signature(seed.seed_code)


def _seed_base_types(seed: SeedRecord) -> set[str]:
    signature = _seed_signature(seed)
    if signature is None:
        return set()
    return {signature.return_type} | {argument.base_type for argument in signature.arguments}


def _seed_has_fp(seed: SeedRecord) -> bool:
    type_profile = str(seed.validation.get("type_profile", ""))
    if "fp" in type_profile:
        return True
    return any(base_type in FLOAT_BASE_TYPES for base_type in _seed_base_types(seed))


def _seed_has_i64(seed: SeedRecord) -> bool:
    return any(base_type in INT64_BASE_TYPES for base_type in _seed_base_types(seed))


def _seed_is_strided(seed: SeedRecord) -> bool:
    validation = seed.validation
    benchmark_profile = str(validation.get("benchmark_profile", ""))
    mutation_profile = str(validation.get("mutation_profile", ""))
    if benchmark_profile == "stride_scan" or mutation_profile not in {"", "read_only"}:
        return True
    signature = _seed_signature(seed)
    if signature is not None and any(STRIDE_NAME_RE.search(argument.name) for argument in signature.arguments):
        return True
    return bool(STRIDE_USE_RE.search(seed.seed_code))


def prompt_profile_intrinsic_whitelist(
    seed: SeedRecord,
    profile_name: str | None = None,
) -> tuple[str, ...]:
    profile_name = profile_name or chosen_prompt_profile(seed)
    static_whitelist = PROMPT_PROFILE_INTRINSIC_WHITELIST.get(profile_name, ())
    if static_whitelist:
        return static_whitelist
    if _seed_has_fp(seed):
        return PROMPT_PROFILE_INTRINSIC_WHITELIST.get("stride_or_mixed_mutation", ())
    return PROMPT_PROFILE_INTRINSIC_WHITELIST.get("vec1d_int", ())


def _seed_type_guidance(seed: SeedRecord, profile_name: str) -> tuple[str, ...]:
    if _seed_has_fp(seed):
        return (
            "This scalar function operates on floating-point values. Keep all data paths in floating-point RVV form and preserve floating-point semantics.",
            "Do not reinterpret floats as integers and do not emit integer-only RVV intrinsics for the main path.",
        )
    if _seed_has_i64(seed):
        return (
            "This scalar function uses 64-bit integer values. Prefer vint64m1_t and e64m1 intrinsics for the main path.",
            "Do not downcast long long or int64_t data to 32-bit lanes just to fit an easier intrinsic name.",
        )
    if profile_name == "stride_or_mixed_mutation":
        return (
            "This scalar function uses strided indexing or mixed side effects. Preserve the exact scalar index computation and only vectorize the safe contiguous or strided data path.",
        )
    return ()


def _anti_hallucination_guidance(seed: SeedRecord, profile_name: str) -> tuple[str, ...]:
    if profile_name == "stride_or_mixed_mutation" and not _seed_has_fp(seed) and not _seed_has_i64(seed):
        return (
            "For strided threshold or clamp logic, prefer __riscv_vlse32_v_i32m1 / __riscv_vsse32_v_i32m1 with __riscv_vmsgt_vx_i32m1_b32, __riscv_vsub_vx_i32m1, and __riscv_vmerge_vxm_i32m1.",
            "Do not invent shorthand helpers such as __riscv_vselect, __riscv_vmin, __riscv_vmax, __riscv_vclamp, mask-count intrinsics, or pseudo compare wrappers.",
            "If a side-effect counter or a second scalar-only bound is awkward to express with the grounded intrinsics, keep that piece scalar instead of inventing a new RVV API.",
        )
    if _seed_has_i64(seed):
        return (
            "For 64-bit integer kernels, copy official e64m1 intrinsic spellings exactly from the whitelist and grounding block. Do not fall back to pseudo e128 APIs or made-up vector helper names.",
        )
    return ()


def _preferred_skeleton_block(seed: SeedRecord, profile_name: str) -> str:
    if profile_name != "stride_or_mixed_mutation" or _seed_has_fp(seed) or _seed_has_i64(seed):
        return ""
    return (
        "Preferred fixed skeleton for the vector data path "
        "(copy these official spellings exactly, then adapt variable names and keep any awkward side-effect counter scalar):\n"
        "ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);\n"
        "for (int i = 0; i < count; ) {\n"
        "    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));\n"
        "    vint32m1_t vs = __riscv_vlse32_v_i32m1(src + i * stride, byte_stride, vl);\n"
        "    vbool32_t gt_high = __riscv_vmsgt_vx_i32m1_b32(vs, high, vl);\n"
        "    vint32m1_t decayed = __riscv_vsub_vx_i32m1(vs, high, vl);\n"
        "    vint32m1_t merged = __riscv_vmerge_vxm_i32m1(decayed, 0, gt_high, vl);\n"
        "    __riscv_vsse32_v_i32m1(dst + i * stride, byte_stride, merged, vl);\n"
        "    i += (int)vl;\n"
        "}\n"
        "Do not invent any new RVV helper around this skeleton.\n"
    )


def _fallback_spill_skeleton_block(seed: SeedRecord, profile_name: str) -> str:
    if profile_name != "stride_or_mixed_mutation" or _seed_has_fp(seed) or _seed_has_i64(seed):
        return ""
    return (
        "Compile-safe fallback skeleton if compare or mask logic is still error-prone "
        "(this fallback is preferred over inventing any new RVV intrinsic):\n"
        "ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);\n"
        "for (int i = 0; i < count; ) {\n"
        "    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));\n"
        "    vint32m1_t vs = __riscv_vlse32_v_i32m1(src + i * stride, byte_stride, vl);\n"
        "    int lane_buf[vl];\n"
        "    __riscv_vse32_v_i32m1(lane_buf, vs, vl);\n"
        "    for (size_t lane = 0; lane < vl; ++lane) {\n"
        "        int value = lane_buf[lane];\n"
        "        if (value < low) {\n"
        "            lane_buf[lane] = low;\n"
        "            changed += 1;\n"
        "        } else if (value > high) {\n"
        "            lane_buf[lane] = high;\n"
        "            changed += 1;\n"
        "        } else {\n"
        "            lane_buf[lane] = value;\n"
        "        }\n"
        "    }\n"
        "    vint32m1_t out = __riscv_vle32_v_i32m1(lane_buf, vl);\n"
        "    __riscv_vsse32_v_i32m1(dst + i * stride, byte_stride, out, vl);\n"
        "    i += (int)vl;\n"
        "}\n"
        "Keep the branchy correction and the changed-counter scalar inside the lane loop if that avoids inventing unsupported mask intrinsics.\n"
    )


def _invalid_symbol_guidance(invalid_symbols: tuple[str, ...] | list[str] | None) -> str:
    if not invalid_symbols:
        return ""
    unique_symbols = list(dict.fromkeys(symbol for symbol in invalid_symbols if symbol))
    if not unique_symbols:
        return ""
    lines = [
        "Invalid symbols from the previous attempt (must not appear again):",
        *[f"- {symbol}" for symbol in unique_symbols],
        "- Copy every RVV function name verbatim from the whitelist, grounding block, or fixed skeleton. Do not improvise spelling.",
    ]
    return "\n".join(lines) + "\n"


def _strict_retry_block() -> str:
    return (
        "Strict retry mode:\n"
        "- In the next response, every __riscv_* identifier must be copied verbatim from the whitelist, grounding block, or fixed skeleton below.\n"
        "- Do not emit any extra __riscv_* symbol, even if it looks similar to a valid one.\n"
        "- Start from the fixed skeleton first and only then adapt scalar indexing, scalar branch logic, or scalar side-effect counters.\n"
    )


def _retry_failure_guidance(failure_stage: str, failure_reason: str) -> tuple[str, ...]:
    if failure_stage == "signature_mismatch":
        return (
            "The previous output changed the function signature. The next response must start with the exact target signature and must not add macros, prose, or labels before it.",
        )
    if failure_reason == "hallucinated_intrinsic":
        return (
            "The previous output invented unsupported RVV symbols. Use only grounded GCC 14 __riscv_* intrinsics from the whitelist, grounding block, or fixed skeleton.",
            "When repairing hallucinated intrinsics, copy the official intrinsic spelling verbatim instead of paraphrasing or shortening it.",
        )
    if failure_stage == "missing_rvv_intrinsic":
        return (
            "The previous output stayed scalar. The next response must contain a real RVV main loop with valid __riscv_* intrinsics.",
        )
    if failure_stage == "non_function_output":
        return (
            "The previous output was not valid function-level C code. Return exactly one compilable C function and nothing else.",
        )
    return ()


def chosen_prompt_profile(seed: SeedRecord) -> str:
    validation = seed.validation
    shape_profile = str(validation.get("shape_profile", ""))
    type_profile = str(validation.get("type_profile", ""))
    benchmark_profile = str(validation.get("benchmark_profile", ""))
    mutation_profile = str(validation.get("mutation_profile", ""))

    if benchmark_profile == "stride_scan" or mutation_profile not in {"", "read_only"}:
        return "stride_or_mixed_mutation"
    if not validation and _seed_is_strided(seed):
        return "stride_or_mixed_mutation"
    if shape_profile.startswith("mat2d"):
        return "mat2d_fp" if ("fp" in type_profile or _seed_has_fp(seed)) else "mat2d_int"
    if "fp" in type_profile or _seed_has_fp(seed):
        return "vec1d_fp"
    return "vec1d_int"


def _target_signature(seed: SeedRecord) -> str:
    signature = parse_function_signature(seed.seed_code)
    if signature is None:
        declaration = seed.seed_code.strip().split("{", 1)[0].strip()
        return declaration or seed.seed_code.strip()
    arguments = ", ".join(argument.declaration for argument in signature.arguments)
    return f"{signature.return_type} {signature.function_name}({arguments})"


def _rvv_cookbook_block() -> str:
    return "\n".join(f"- {line}" for line in RVV_COOKBOOK_LINES)


def render_prompt(
    seed: SeedRecord,
    grounding_block: str = "",
    *,
    prompt_profile: str | None = None,
    intrinsic_whitelist: tuple[str, ...] | list[str] | None = None,
) -> str:
    header_block = "\n".join(seed.headers)
    prompt_context = seed.prompt_context.strip()
    extra_context = f"\nAdditional constraints:\n{prompt_context}\n" if prompt_context else ""
    header_section = f"\nRequired headers:\n{header_block}\n" if header_block else ""
    profile_name = prompt_profile or chosen_prompt_profile(seed)
    profile_guidance = "\n".join(f"- {line}" for line in PROMPT_PROFILE_GUIDANCE[profile_name])
    type_guidance = "\n".join(
        f"- {line}" for line in _seed_type_guidance(seed, profile_name)
    )
    anti_hallucination_guidance = "\n".join(
        f"- {line}" for line in _anti_hallucination_guidance(seed, profile_name)
    )
    preferred_skeleton = _preferred_skeleton_block(seed, profile_name)
    fallback_spill_skeleton = _fallback_spill_skeleton_block(seed, profile_name)
    whitelist = ", ".join(intrinsic_whitelist or prompt_profile_intrinsic_whitelist(seed, profile_name))
    forbidden_symbols = ", ".join(FORBIDDEN_RVV_SYMBOLS)
    target_signature = _target_signature(seed)
    cookbook = _rvv_cookbook_block()
    return (
        "Rewrite the following scalar C function using RISC-V RVV intrinsics.\n"
        "Requirements:\n"
        "- Preserve the original function signature and semantics.\n"
        "- Return function-level code only.\n"
        "- Do not include main(), test scaffolding, explanations, or markdown fences.\n"
        "- Keep headers minimal and valid for <riscv_vector.h> based code.\n"
        "- Handle tails and masks safely when needed.\n"
        "- The first non-empty line of the response must be the exact target signature shown below.\n"
        "- Do not emit #define, define, typedef, struct, enum, template, reinterpret_cast, std::, placeholder text, or any prose before or after the function.\n"
        "- Target GCC 14 style <riscv_vector.h> intrinsics on rv64 and use the exact __riscv_* names.\n"
        "- Use only official GCC 14 RVV vector types from <riscv_vector.h>, such as vint32m1_t, vuint32m1_t, vfloat32m1_t, and vbool32_t when needed.\n"
        "- Use forms such as __riscv_vsetvl_e32m1, __riscv_vle32_v_i32m1, __riscv_vse32_v_i32m1.\n"
        "- The dominant throughput loop must be vectorized with __riscv_* intrinsics; do not keep the scalar main loop as the primary implementation.\n"
        "- Reject fake optimization: a token RVV intrinsic outside the core loop does not count as a valid rewrite.\n"
        f"- Prefer this intrinsic whitelist for the main path: {whitelist}.\n"
        "- Do not use legacy or pseudo names like vsetvl_e32m1, vle32_v_i32m1, vx_lui, vlmax_v, or invented typedefs/macros.\n"
        f"- Never emit pseudo RVV symbols or helper wrappers such as {forbidden_symbols}.\n"
        "- Do not add typedef, #define, struct, enum, inline helper wrappers, helper functions, or placeholder vector utility APIs.\n"
        "- If you use masked intrinsics, follow the exact GCC intrinsic signature from <riscv_vector.h>; prefer unmasked forms when possible.\n"
        "- If full vectorization is difficult, vectorize the largest safe main path with RVV intrinsics and leave only tails, boundary handling, or unavoidable per-lane correction scalar. Never invent a new intrinsic.\n"
        "- Prefer a single vectorized main path and keep scalar setup/tail handling minimal.\n"
        f"- Prompt profile: {profile_name}\n"
        "Target signature (must match exactly):\n"
        f"{target_signature}\n"
        "RVV usage guidance:\n"
        f"{cookbook}\n"
        f"{profile_guidance}\n"
        f"{type_guidance}\n"
        f"{anti_hallucination_guidance}\n"
        f"{preferred_skeleton}"
        f"{fallback_spill_skeleton}"
        f"{grounding_block}"
        f"{extra_context}"
        f"{header_section}"
        "\nScalar function:\n"
        f"{seed.seed_code.strip()}\n"
    )


def render_compile_feedback_prompt(
    seed: SeedRecord,
    previous_candidate: str,
    compile_feedback: str,
    retry_index: int,
    failure_stage: str = "compile_fail",
    failure_reason: str = "other_compile_error",
    grounding_block: str = "",
    prompt_profile: str | None = None,
    intrinsic_whitelist: tuple[str, ...] | list[str] | None = None,
    invalid_symbols: tuple[str, ...] | list[str] | None = None,
) -> str:
    header_block = "\n".join(seed.headers)
    prompt_context = seed.prompt_context.strip()
    extra_context = f"\nAdditional constraints:\n{prompt_context}\n" if prompt_context else ""
    header_section = f"\nRequired headers:\n{header_block}\n" if header_block else ""
    profile_name = prompt_profile or chosen_prompt_profile(seed)
    profile_guidance = "\n".join(f"- {line}" for line in PROMPT_PROFILE_GUIDANCE[profile_name])
    type_guidance = "\n".join(
        f"- {line}" for line in _seed_type_guidance(seed, profile_name)
    )
    anti_hallucination_guidance = "\n".join(
        f"- {line}" for line in _anti_hallucination_guidance(seed, profile_name)
    )
    retry_guidance = "\n".join(
        f"- {line}" for line in _retry_failure_guidance(failure_stage, failure_reason)
    )
    invalid_symbol_guidance = _invalid_symbol_guidance(invalid_symbols)
    preferred_skeleton = _preferred_skeleton_block(seed, profile_name)
    fallback_spill_skeleton = _fallback_spill_skeleton_block(seed, profile_name)
    strict_retry_block = _strict_retry_block()
    whitelist = ", ".join(intrinsic_whitelist or prompt_profile_intrinsic_whitelist(seed, profile_name))
    forbidden_symbols = ", ".join(FORBIDDEN_RVV_SYMBOLS)
    target_signature = _target_signature(seed)
    cookbook = _rvv_cookbook_block()
    return (
        "The previous RISC-V RVV rewrite failed validation and must be rewritten from scratch.\n"
        f"Retry attempt: {retry_index}\n"
        f"Failure stage: {failure_stage}\n"
        f"Failure reason: {failure_reason}\n"
        "Rewrite the function from scratch and fix the reported validation errors.\n"
        "Requirements:\n"
        "- Preserve the original function signature and semantics.\n"
        "- Return function-level code only.\n"
        "- Do not include main(), test scaffolding, explanations, or markdown fences.\n"
        "- Keep headers minimal and valid for <riscv_vector.h> based code.\n"
        "- Handle tails and masks safely when needed.\n"
        "- The first non-empty line of the response must be the exact target signature shown below.\n"
        "- Do not emit #define, define, typedef, struct, enum, template, reinterpret_cast, std::, placeholder text, or any prose before or after the function.\n"
        "- Target GCC 14 style <riscv_vector.h> intrinsics on rv64 and use the exact __riscv_* names.\n"
        "- Use only official GCC 14 RVV vector types from <riscv_vector.h>, such as vint32m1_t, vuint32m1_t, vfloat32m1_t, and vbool32_t when needed.\n"
        "- Use forms such as __riscv_vsetvl_e32m1, __riscv_vle32_v_i32m1, __riscv_vse32_v_i32m1.\n"
        "- The dominant throughput loop must be vectorized with __riscv_* intrinsics; do not keep the scalar main loop as the primary implementation.\n"
        "- Reject fake optimization: a token RVV intrinsic outside the core loop does not count as a valid rewrite.\n"
        f"- Prefer this intrinsic whitelist for the main path: {whitelist}.\n"
        "- Do not use legacy or pseudo names like vsetvl_e32m1, vle32_v_i32m1, vx_lui, vlmax_v, or invented typedefs/macros.\n"
        f"- Never emit pseudo RVV symbols or helper wrappers such as {forbidden_symbols}.\n"
        "- Do not add typedef, #define, struct, enum, inline helper wrappers, helper functions, or placeholder vector utility APIs.\n"
        "- If you use masked intrinsics, follow the exact GCC intrinsic signature from <riscv_vector.h>; prefer unmasked forms when possible.\n"
        "- The final function must explicitly use RVV intrinsics; scalar-only rewrites are not acceptable.\n"
        "- Prefer a single vectorized main path and keep scalar setup/tail handling minimal.\n"
        f"- Prompt profile: {profile_name}\n"
        "Target signature (must match exactly):\n"
        f"{target_signature}\n"
        "RVV usage guidance:\n"
        f"{cookbook}\n"
        f"{profile_guidance}\n"
        f"{type_guidance}\n"
        f"{anti_hallucination_guidance}\n"
        f"{retry_guidance}\n"
        f"{strict_retry_block}"
        f"{invalid_symbol_guidance}"
        f"{preferred_skeleton}"
        f"{fallback_spill_skeleton}"
        f"{grounding_block}"
        f"{extra_context}"
        f"{header_section}"
        "\nOriginal scalar function:\n"
        f"{seed.seed_code.strip()}\n"
        "\nPrevious failing candidate:\n"
        f"{previous_candidate.strip()}\n"
        "\nValidation diagnostics:\n"
        f"{compile_feedback.strip()}\n"
    )


def scalar_variant_specs(per_snippet: int) -> list[tuple[str, str]]:
    return scalar_variant_specs_for_prompt(per_snippet, prompt_version="codenet_fission_v1")


def is_simple_seed_prompt_version(prompt_version: str) -> bool:
    return prompt_version.startswith("codenet_simple_seed")


def is_fp_simple_seed_prompt_version(prompt_version: str) -> bool:
    return prompt_version.startswith("codenet_simple_seed_fp")


def is_fp16acc32_simple_seed_prompt_version(prompt_version: str) -> bool:
    return prompt_version.startswith("codenet_simple_seed_fp16acc32")


def scalar_variant_specs_for_prompt(
    per_snippet: int,
    prompt_version: str,
) -> list[tuple[str, str]]:
    if is_simple_seed_prompt_version(prompt_version):
        variants = SIMPLE_SCALAR_VARIANT_FOCUS[:per_snippet]
        if len(variants) >= per_snippet:
            return variants
        generated = list(variants)
        for index in range(len(generated), per_snippet):
            generated.append(
                (
                    f"simple_seed_{index + 1}",
                    "继续保持简单：单主循环、少参数、少分支，且不要引入局部数组或复杂多阶段算法。",
                )
            )
        return generated
    variants = SCALAR_VARIANT_FOCUS[:per_snippet]
    if len(variants) >= per_snippet:
        return variants
    generated = list(variants)
    for index in range(len(generated), per_snippet):
        generated.append(
            (
                f"variant_{index + 1}",
                "保持与已有候选显著不同，仍需输出包含循环与数组/矩阵访问的标量 C 函数。",
            )
        )
    return generated


def render_scalar_seed_prompt(
    snippet: CodeNetSnippetRecord,
    variant_id: str,
    variant_focus: str,
    prompt_version: str,
) -> str:
    if is_simple_seed_prompt_version(prompt_version):
        fp_requirement_block = ""
        if is_fp_simple_seed_prompt_version(prompt_version):
            fp_requirement_block = (
                "- 本批次必须生成浮点类型函数：函数签名必须显式包含 `float` 或 `double` 数据通路，优先使用 `float *restrict` / `double *restrict` 输入输出缓冲区。\n"
                "- 主循环必须真正处理浮点数组或浮点矩阵，不要只在整数函数里加入 `(double)` 强转、`sqrt((double)n)` 或其它伪浮点痕迹来糊弄门禁。\n"
                "- 至少一个输入或输出 buffer 应该是 `float*` / `double*` 或对应数组形态；`n`、`rows`、`cols` 这类尺寸参数仍可保持整数类型。\n\n"
            )
        elif is_fp16acc32_simple_seed_prompt_version(prompt_version):
            fp_requirement_block = (
                "- 本批次必须生成“fp16 加载、fp32 运算”的函数：函数签名中至少包含一个 `const _Float16 *restrict` 输入 buffer，主计算必须在 `float`（必要时可用 `double` 做少量最终归约）中完成。\n"
                "- 必须显式体现从 `_Float16` 到 `float` 的升宽，例如 `float x = (float)in[i];`；不要把 `_Float16` 直接作为主算术类型一路运算到底。\n"
                "- 优先生成 `float *restrict` 输出 buffer 或 `float` 返回值；v1 不要求 `_Float16` 输出，也不要为了凑格式引入额外的 half buffer 写回。\n"
                "- 片段的原始数学意图要保留，但应改写成最小可用、单主循环、连续访存的标量 baseline，方便后续改写为“vle16 -> widening -> f32 arithmetic”。\n\n"
            )
        return (
            "你正在为 RVV (RISC-V Vector Extension) DPO 数据集构建尽可能简单、且极易被向量化的标量 C 种子函数。\n"
            f"Prompt version: {prompt_version}\n"
            f"Variant: {variant_id}\n\n"
            "【任务目标】\n"
            "请将下面的代码片段补全为一个最小可用的完整、标准 C 函数。该函数必须严格保留原始代码的数学与计算逻辑，同时其结构必须为后续的 RVV 向量化重写提供最佳的标量基线。\n\n"
            "【核心要求：极简与逻辑保留】\n"
            "- 忠于原意：必须严格保留原始片段的核心计算与访存语义，仅做使其能成功编译和运行的“最小化补全”。允许吸收循环骨架，但绝对不要重建原题的复杂业务流程或完整数据结构。\n"
            "- 最小包装：优先只保留一个主计算循环。如果必须初始化或收尾，最多增加极短的辅助循环。函数参数尽量少，代码尽量短。\n"
            "- 剥离复杂性：只允许使用少量标量临时变量。严禁声明局部数组、矩阵、队列、栈、哈希表或工作缓冲区。\n\n"
            "【核心要求：向量化友好 (Vectorization-Friendly)】\n"
            "- 循环结构：必须包含至少一个清晰、规则、可计数的 `for` 或 `while` 循环（优先采用 `for (int i = 0; i < n; ++i)`）。\n"
            "- 访存模式（关键）：强制要求连续访存（Unit-stride）或固定步长。优先使用一维数组参数；仅当片段明显是二维逻辑时才保留简单的线性平铺索引（如 `i * width + j`）。\n"
            "- 指针别名：函数签名中的指针/数组参数建议尽可能使用 `restrict` 关键字（如 `float *restrict a`），以明确向编译器和后续模型表明无数据依赖。\n"
            "- 消除跨迭代依赖：绝对避免除标准归约（Reduction，如累加、求最大最小值）之外的跨迭代数据依赖（Loop-carried dependency，例如 `a[i] = a[i-1] + 1`）。确保每次迭代是相互独立或逐元素平行的。\n"
            "- 控制流平坦化：主循环必须是“Load -> ALU/CMP -> Store”的直线型结构。严禁在热点循环中使用深层嵌套 `if/else`、`break`、`continue` 或 `return`（即禁止早退）。必须将条件判断转换为可直接映射为 RVV 掩码（Mask）操作的简单条件更新或三元运算符（`? :`）。\n"
            "- 禁用复杂算法：严禁引入分块（Blocking）、区域生长、图搜索、动态规划、队列推进、多阶段扫描或需要复杂回溯的写法。\n\n"
            f"{fp_requirement_block}"
            "【严格限制】\n"
            "- 只能输出一个完整的 C 语言函数，绝对禁止输出任何解释、Markdown 格式、头文件、`main()` 函数或测试代码。\n"
            "- 必须保持纯标量实现，绝对禁止使用任何 RVV/SIMD intrinsics、内联汇编、OpenMP、C++ 模板或类。\n"
            "- 必须兼容 `gcc -std=c11` 语法标准。\n"
            "- 绝对避免 I/O 操作、全局状态、宏驱动代码和动态内存分配（`malloc`/`free`）。\n\n"
            "【上下文信息】\n"
            f"- 额外偏好：{variant_focus}\n"
            f"- 片段语言：{snippet.language}\n"
            f"- 循环类型：{snippet.loop_kind}\n\n"
            "【种子片段】\n"
            f"{snippet.snippet_text.strip()}\n"
        )
    return (
        "你正在为 RVV DPO 数据集构建非模板化的标量 C 种子函数。\n"
        f"Prompt version: {prompt_version}\n"
        f"Variant: {variant_id}\n"
        "任务：请以此代码片段为灵感，构思一个完整的、包含数组操作或矩阵计算的 C 语言函数。\n"
        "要求：\n"
        "- 只能输出一个完整的 C 语言函数，不能输出解释、Markdown、头文件、main() 或测试代码。\n"
        "- 必须保留标量实现，不得使用 RVV、SIMD、intrinsics、OpenMP、C++ 模板或类。\n"
        "- 函数体内必须包含至少一个 for/while 循环。\n"
        "- 函数体内必须包含数组、指针偏移或矩阵访问。\n"
        "- 允许从种子片段吸收算法灵感，但不能直接照抄或做模板化改写。\n"
        "- 代码需要兼容 gcc -std=c11 的语法检查。\n"
        "- 避免 I/O、全局状态、宏驱动代码和动态分配。\n"
        f"- 变体要求：{variant_focus}\n"
        f"- 片段语言：{snippet.language}\n"
        f"- 循环类型：{snippet.loop_kind}\n"
        "\n种子片段：\n"
        f"{snippet.snippet_text.strip()}\n"
    )


def render_scalar_seed_retry_prompt(
    snippet: CodeNetSnippetRecord,
    variant_id: str,
    variant_focus: str,
    prompt_version: str,
    failure_reasons: list[str],
) -> str:
    reason_block = "\n".join(f"- {reason}" for reason in failure_reasons) if failure_reasons else "- 上一次输出未通过自动门禁。"
    if is_simple_seed_prompt_version(prompt_version):
        fp_retry_block = ""
        if is_fp_simple_seed_prompt_version(prompt_version):
            fp_retry_block = (
                "- 本批次只接受浮点类型函数：函数签名必须显式带 `float` 或 `double` 数据通路，优先使用浮点 buffer 参数。\n"
                "- 严禁输出整数主通路函数再靠 `(double)` 强转伪装成 FP；主循环必须直接读取、计算并写回浮点数据。\n\n"
            )
        elif is_fp16acc32_simple_seed_prompt_version(prompt_version):
            fp_retry_block = (
                "- 本批次只接受“fp16 输入、fp32 运算”的函数：签名中至少要有一个 `const _Float16 *restrict` 输入 buffer。\n"
                "- 主循环必须显式把 `_Float16` 输入升宽到 `float` 后再运算；不要生成纯 `_Float16` 主通路，也不要退化成只含 `float`/`double` 参数的普通 FP 函数。\n"
                "- 优先保留 `float *restrict` 输出或 `float` 返回值，避免引入不必要的额外 half 输出 buffer。\n\n"
            )
        return (
            "你正在修复一个未通过“简单度与格式门禁”的标量 C 种子函数。你需要基于反馈重新生成。\n"
            f"Prompt version: {prompt_version}_retry_v1\n"
            f"Variant: {variant_id}\n\n"
            "【上一次失败原因 (CRITICAL)】\n"
            f"{reason_block}\n"
            "请深刻反思上述错误，在本次生成中绝对避免重复之前的复杂结构或格式违规！\n\n"
            "【格式绝对红线 (FORMATTING RED LINES)】\n"
            "- 零容忍额外文本：只能输出一个完整的 C 语言函数。绝对不允许输出任何解释、注释、Markdown 标记（如 ```c 和 ```）。\n"
            "- 严格边界：输出的第一行必须直接是函数签名（包含返回值和函数名），输出的最后一行必须以该函数的右花括号 `}` 结束，没有任何多余的换行或字符。\n"
            "- 纯净函数体：严禁包含 `#include` 头文件、宏定义 (`#define`)、`typedef`、`struct`、`enum`、全局变量、辅助函数、`main()` 函数或测试代码。\n\n"
            "【核心要求：极简逻辑与最小补全】\n"
            "- 最小可用：函数必须是对种子片段的最小化补全，坚决不要发散成多阶段算法或引入原本不存在的复杂业务问题。\n"
            "- 循环最简：优先只保留一个主计算循环。如果必须有初始化或收尾，最多再增加极短的辅助循环。代码必须尽量短，参数必须尽量少。\n"
            "- 内存最简：只允许使用少量标量临时变量。绝对禁止声明局部数组、局部矩阵、队列、栈、哈希表或工作缓冲区。\n\n"
            "【核心要求：最大化 RVV 向量化潜力】\n"
            "- 访存模式：函数体内必须包含显式的数组、矩阵或指针偏移访问（例如 `arr[i]`、`matrix[r * cols + c]`、`*(ptr + idx)`）。强制优先使用一维数组参数和连续/固定步长访存。\n"
            "- 循环结构：必须包含至少一个清晰、可计数的 `for` 或 `while` 循环（优先 `for (int i = 0; i < n; ++i)`）。\n"
            "- 控制流平坦化：主循环必须是“Load -> 算术/比较 -> Store”的直线型逐元素计算。必须将条件判断写成逐元素条件更新或计数，严禁生成深层 `if/else` 树或循环内早退（`break`/`return`）。\n"
            "- 消除依赖：严格避免前后迭代强耦合或递推状态链。推荐纯逐元素更新或简单的标量归约（Reduction）。\n\n"
            f"{fp_retry_block}"
            "【严格限制的复杂性】\n"
            "- 绝对禁止引入块化/分块 (Blocking)、区域生长、图搜索/图遍历、动态规划、矩阵幂、多阶段扫描、邻域泛洪或类似复杂算法。\n"
            "- 必须保持纯标量实现，严禁使用任何 RVV、SIMD、intrinsics、OpenMP、C++ 模板或类。\n"
            "- 必须完美兼容 `gcc -std=c11` 语法检查。\n\n"
            "【上下文信息】\n"
            f"- 额外偏好：{variant_focus}\n"
            f"- 片段语言：{snippet.language}\n"
            f"- 循环类型：{snippet.loop_kind}\n\n"
            "【种子片段】\n"
            f"{snippet.snippet_text.strip()}\n"
        )
    return (
        "你正在修复一个未通过自动门禁的标量 C 种子函数，请重新生成。\n"
        f"Prompt version: {prompt_version}_retry_v2\n"
        f"Variant: {variant_id}\n"
        "硬性要求：\n"
        "- 只能输出一个完整的 C 语言函数。\n"
        "- 输出第一行必须直接是函数签名，最后一行必须以该函数的右花括号结束。\n"
        "- 不允许输出解释、注释、Markdown、头文件、宏、typedef、struct、enum、全局变量、辅助函数、main()、测试代码。\n"
        "- 必须保持标量实现，不得使用 RVV、SIMD、intrinsics、OpenMP、C++ 模板或类。\n"
        "- 函数体内必须包含至少一个 for/while 循环。\n"
        "- 函数体内必须包含显式数组、矩阵或指针偏移访问，例如 arr[i]、matrix[r * cols + c]、*(ptr + idx)。\n"
        "- 代码需要兼容 gcc -std=c11 的语法检查。\n"
        f"- 变体要求：{variant_focus}\n"
        f"- 片段语言：{snippet.language}\n"
        f"- 循环类型：{snippet.loop_kind}\n"
        "上一次失败原因：\n"
        f"{reason_block}\n"
        "请直接输出修正后的函数，不要重复之前的格式错误。\n"
        "\n种子片段：\n"
        f"{snippet.snippet_text.strip()}\n"
    )
