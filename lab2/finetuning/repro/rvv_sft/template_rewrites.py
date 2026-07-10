from __future__ import annotations

import re

from rvv_sft.models import SeedRecord
from rvv_sft.prompts import chosen_prompt_profile
from rvv_sft.validation_templates import FunctionSignature, parse_function_signature


STRIDE_NAME_RE = re.compile(r"(stride|step|pitch|inc|ld)", re.IGNORECASE)
COUNT_NAME_RE = re.compile(r"(count|len|size|n)", re.IGNORECASE)
LOW_NAME_RE = re.compile(r"(low|min)", re.IGNORECASE)
HIGH_NAME_RE = re.compile(r"(high|max|upper)", re.IGNORECASE)
MODE_NAME_RE = re.compile(r"(mode|flag|reset|keep)", re.IGNORECASE)


def _normalized_seed_code(seed_code: str) -> str:
    return " ".join(seed_code.split())


def _has_simple_stride_clamp_body(
    seed_code: str,
    *,
    low_name: str,
    high_name: str,
) -> bool:
    normalized = _normalized_seed_code(seed_code)
    return (
        f"< {low_name}" in normalized
        and f"> {high_name}" in normalized
        and "changed" in normalized
        and "dst[" in normalized
    )


def _match_simple_stride_clamp_i32(
    signature: FunctionSignature,
    seed: SeedRecord,
    prompt_profile: str,
) -> bool:
    if prompt_profile != "stride_or_mixed_mutation":
        return False
    if signature.return_type != "int" or len(signature.arguments) != 6:
        return False
    src, dst, count, stride, low, high = signature.arguments
    if not (src.is_pointer and src.is_const and src.base_type == "int"):
        return False
    if not (dst.is_pointer and not dst.is_const and dst.base_type == "int"):
        return False
    scalar_args = (count, stride, low, high)
    if any(arg.is_pointer or arg.base_type != "int" for arg in scalar_args):
        return False
    if not COUNT_NAME_RE.search(count.name):
        return False
    if not STRIDE_NAME_RE.search(stride.name):
        return False
    if not LOW_NAME_RE.search(low.name):
        return False
    if not HIGH_NAME_RE.search(high.name):
        return False
    return _has_simple_stride_clamp_body(
        seed.seed_code,
        low_name=low.name,
        high_name=high.name,
    )


def _has_simple_stride_update_reduce_body(
    seed_code: str,
    *,
    upper_name: str,
    mode_name: str,
) -> bool:
    normalized = _normalized_seed_code(seed_code)
    upper_access = re.compile(rf"{re.escape(upper_name)}\s*\[\s*[A-Za-z_]\w*\s*\]")
    delta_update = re.compile(
        rf"\bdelta\s*=\s*{re.escape(upper_name)}\s*\[\s*[A-Za-z_]\w*\s*\]\s*-\s*value\b"
    )
    return (
        f"if ({mode_name})" in normalized
        and "value < 0" in normalized
        and "continue;" in normalized
        and "value + delta / 2" in normalized
        and bool(upper_access.search(normalized))
        and bool(delta_update.search(normalized))
    )


def _match_simple_stride_update_reduce_i32(
    signature: FunctionSignature,
    seed: SeedRecord,
    prompt_profile: str,
) -> bool:
    if prompt_profile != "stride_or_mixed_mutation":
        return False
    if signature.return_type != "int" or len(signature.arguments) != 5:
        return False
    data, upper, count, stride, mode = signature.arguments
    if not (data.is_pointer and not data.is_const and data.base_type == "int"):
        return False
    if not (upper.is_pointer and upper.is_const and upper.base_type == "int"):
        return False
    scalar_args = (count, stride, mode)
    if any(arg.is_pointer or arg.base_type != "int" for arg in scalar_args):
        return False
    if not COUNT_NAME_RE.search(count.name):
        return False
    if not STRIDE_NAME_RE.search(stride.name):
        return False
    if not HIGH_NAME_RE.search(upper.name):
        return False
    if not MODE_NAME_RE.search(mode.name):
        return False
    return _has_simple_stride_update_reduce_body(
        seed.seed_code,
        upper_name=upper.name,
        mode_name=mode.name,
    )


def _render_signature(signature: FunctionSignature) -> str:
    arguments = ", ".join(argument.declaration for argument in signature.arguments) or "void"
    return f"{signature.return_type} {signature.function_name}({arguments})"


def _build_simple_stride_clamp_i32_candidate(signature: FunctionSignature) -> tuple[str, str]:
    src, dst, count, stride, low, high = signature.arguments
    signature_text = _render_signature(signature)
    code = (
        f"{signature_text}\n"
        "{\n"
        "    int changed = 0;\n"
        f"    ptrdiff_t byte_stride = (ptrdiff_t){stride.name} * (ptrdiff_t)sizeof(int);\n"
        f"    for (int i = 0; i < {count.name}; ) {{\n"
        f"        size_t vl = __riscv_vsetvl_e32m1((size_t)({count.name} - i));\n"
        f"        vint32m1_t vs = __riscv_vlse32_v_i32m1({src.name} + i * {stride.name}, byte_stride, vl);\n"
        "        int lane_buf[vl];\n"
        "        __riscv_vse32_v_i32m1(lane_buf, vs, vl);\n"
        "        for (size_t lane = 0; lane < vl; ++lane) {\n"
        "            int value = lane_buf[lane];\n"
        f"            if (value < {low.name}) {{\n"
        f"                lane_buf[lane] = {low.name};\n"
        "                changed += 1;\n"
        f"            }} else if (value > {high.name}) {{\n"
        f"                lane_buf[lane] = {high.name};\n"
        "                changed += 1;\n"
        "            } else {\n"
        "                lane_buf[lane] = value;\n"
        "            }\n"
        "        }\n"
        "        vint32m1_t out = __riscv_vle32_v_i32m1(lane_buf, vl);\n"
        f"        __riscv_vsse32_v_i32m1({dst.name} + i * {stride.name}, byte_stride, out, vl);\n"
        "        i += (int)vl;\n"
        "    }\n"
        "    return changed;\n"
        "}\n"
    )
    return code, "simple_stride_clamp_i32_v1"


def _build_simple_stride_update_reduce_i32_candidate(
    signature: FunctionSignature,
) -> tuple[str, str]:
    data, upper, count, stride, mode = signature.arguments
    signature_text = _render_signature(signature)
    code = (
        f"{signature_text}\n"
        "{\n"
        "    int total = 0;\n"
        f"    ptrdiff_t byte_stride = (ptrdiff_t){stride.name} * (ptrdiff_t)sizeof(int);\n"
        f"    for (int i = 0; i < {count.name}; ) {{\n"
        f"        size_t vl = __riscv_vsetvl_e32m1((size_t)({count.name} - i));\n"
        f"        vint32m1_t vx = __riscv_vlse32_v_i32m1({data.name} + i * {stride.name}, byte_stride, vl);\n"
        f"        vint32m1_t vupper = __riscv_vle32_v_i32m1({upper.name} + i, vl);\n"
        "        int x_buf[vl];\n"
        "        int upper_buf[vl];\n"
        "        __riscv_vse32_v_i32m1(x_buf, vx, vl);\n"
        "        __riscv_vse32_v_i32m1(upper_buf, vupper, vl);\n"
        "        for (size_t lane = 0; lane < vl; ++lane) {\n"
        "            int value = x_buf[lane];\n"
        "            int cap = upper_buf[lane];\n"
        f"            if ({mode.name}) {{\n"
        "                if (value < 0) {\n"
        "                    x_buf[lane] = 0;\n"
        "                    continue;\n"
        "                }\n"
        "                if (value > cap) {\n"
        "                    value = cap;\n"
        "                }\n"
        "            } else {\n"
        "                int delta = cap - value;\n"
        "                if (delta < 0) {\n"
        "                    value = cap;\n"
        "                } else {\n"
        "                    value = value + delta / 2;\n"
        "                }\n"
        "            }\n"
        "            x_buf[lane] = value;\n"
        "            total += value;\n"
        "        }\n"
        "        vint32m1_t out = __riscv_vle32_v_i32m1(x_buf, vl);\n"
        f"        __riscv_vsse32_v_i32m1({data.name} + i * {stride.name}, byte_stride, out, vl);\n"
        "        i += (int)vl;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    return code, "simple_stride_update_reduce_i32_v1"


def build_template_candidate(
    seed: SeedRecord,
    prompt_profile: str | None = None,
) -> tuple[str, str] | None:
    signature = parse_function_signature(seed.seed_code)
    if signature is None:
        return None
    resolved_prompt_profile = prompt_profile or chosen_prompt_profile(seed)
    if not _match_simple_stride_clamp_i32(signature, seed, resolved_prompt_profile):
        if not _match_simple_stride_update_reduce_i32(signature, seed, resolved_prompt_profile):
            return None
        return _build_simple_stride_update_reduce_i32_candidate(signature)
    return _build_simple_stride_clamp_i32_candidate(signature)
