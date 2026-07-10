from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rvv_sft.config import ProjectConfig
from rvv_sft.io_utils import (
    FUNCTION_RE,
    is_probable_function_match,
    read_json,
    read_jsonl,
    strip_comments,
    write_json_atomic,
    write_jsonl_atomic,
)


SIMPLE_FIXED_TEMPLATE_VERSION = "v2"
SIMPLE_FIXED_TEMPLATE_ID = "simple_fixed_v2"
VALIDATION_COVERAGE_REPORT = "validation_template_coverage.json"
VALIDATION_TIERS = {"compile_only": 0, "differential": 1, "benchmarked": 2}
COMMON_HEADERS = ["<stddef.h>", "<stdint.h>", "<stdbool.h>", "<math.h>", "<string.h>"]
INT_BASE_TYPES = {
    "int",
    "short",
    "unsigned short",
    "unsigned int",
    "long",
    "unsigned long",
    "long long",
    "unsigned long long",
    "unsigned char",
    "char",
    "_Bool",
    "uint32_t",
}
FLOAT_BASE_TYPES = {"float", "double", "_Float16"}
SUPPORTED_BASE_TYPES = INT_BASE_TYPES | FLOAT_BASE_TYPES
POINTER_BUFFER_HINTS = (
    "src",
    "input",
    "lhs",
    "rhs",
    "matrix",
    "grid",
    "image",
    "signal",
    "array",
    "buf",
    "out",
    "dst",
    "output",
    "mask",
    "map",
    "hist",
    "vis",
    "flag",
    "lane",
    "score",
    "prefix",
    "sum",
)
SCALAR_POINTER_HINTS = ("best", "gap", "avg", "mean", "count", "total", "sum_out", "ans", "res", "ret", "result")
ROWS_HINTS = {"rows", "row_count", "height", "h", "m", "r"}
COLS_HINTS = {"cols", "col_count", "width", "w", "ncols", "c"}
LENGTH_HINTS = {"n", "len", "length", "count", "size"}
INDEX_HINTS = {"i", "j", "k", "idx", "index", "pos", "x", "y", "t"}
QUALIFIER_TOKENS = {"const", "restrict", "volatile", "static", "register"}
RETURN_POINTER_FALLBACK_CHARS = 64
POINTER_ARRAY_STRING_WIDTH = 24
POINTER_ARRAY_SLOT_BYTES = 8
DEFAULT_BUFFER_FLOOR = 16384
DEFAULT_STRIDED_BUFFER_FLOOR = 4096
DEFAULT_CHAR_BUFFER_FLOOR = 4096
DEFAULT_POINTER_ARRAY_OUTER_FLOOR = 64


VALIDATION_RUNTIME_H = """#ifndef RVV_VALIDATION_RUNTIME_H
#define RVV_VALIDATION_RUNTIME_H

#include <stdint.h>

typedef struct {
    uint64_t state;
} rvv_rng_state;

void rvv_rng_seed(rvv_rng_state *rng, uint64_t seed);
uint32_t rvv_rng_next_u32(rvv_rng_state *rng);
int rvv_rng_i32(rvv_rng_state *rng, int low, int high);
long long rvv_rng_i64(rvv_rng_state *rng, long long low, long long high);
unsigned int rvv_rng_u32(rvv_rng_state *rng, unsigned int low, unsigned int high);
unsigned long long rvv_rng_u64(rvv_rng_state *rng, unsigned long long low, unsigned long long high);
float rvv_rng_f32(rvv_rng_state *rng, float low, float high);
double rvv_rng_f64(rvv_rng_state *rng, double low, double high);
uint64_t rvv_now_ns(void);

#endif
"""


VALIDATION_RUNTIME_C = """#include "validation_runtime.h"

#include <time.h>

void rvv_rng_seed(rvv_rng_state *rng, uint64_t seed) {
    rng->state = seed ? seed : 0x9E3779B97F4A7C15ULL;
}

uint32_t rvv_rng_next_u32(rvv_rng_state *rng) {
    uint64_t x = rng->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng->state = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

int rvv_rng_i32(rvv_rng_state *rng, int low, int high) {
    uint32_t span = (uint32_t)(high - low + 1);
    return low + (int)(rvv_rng_next_u32(rng) % span);
}

long long rvv_rng_i64(rvv_rng_state *rng, long long low, long long high) {
    uint64_t span = (uint64_t)(high - low + 1);
    uint64_t value = ((uint64_t)rvv_rng_next_u32(rng) << 32) | rvv_rng_next_u32(rng);
    return low + (long long)(value % span);
}

unsigned int rvv_rng_u32(rvv_rng_state *rng, unsigned int low, unsigned int high) {
    uint32_t span = high - low + 1U;
    return low + (rvv_rng_next_u32(rng) % span);
}

unsigned long long rvv_rng_u64(rvv_rng_state *rng, unsigned long long low, unsigned long long high) {
    unsigned long long span = high - low + 1ULL;
    unsigned long long value = ((unsigned long long)rvv_rng_next_u32(rng) << 32) | rvv_rng_next_u32(rng);
    return low + (value % span);
}

float rvv_rng_f32(rvv_rng_state *rng, float low, float high) {
    float scale = (float)rvv_rng_next_u32(rng) / 4294967295.0f;
    return low + (high - low) * scale;
}

double rvv_rng_f64(rvv_rng_state *rng, double low, double high) {
    double scale = (double)rvv_rng_next_u32(rng) / 4294967295.0;
    return low + (high - low) * scale;
}

uint64_t rvv_now_ns(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
"""


@dataclass
class ParameterSpec:
    declaration: str
    name: str
    base_type: str
    is_const: bool
    is_pointer: bool
    array_dims: list[str]
    role: str
    is_function_pointer: bool = False
    is_pointer_to_array: bool = False
    pointer_depth: int = 0
    callback_return_type: str = ""
    callback_argument_declarations: list[str] = field(default_factory=list)

    @property
    def array_rank(self) -> int:
        return len(self.array_dims)

    @property
    def is_scalar(self) -> bool:
        return not self.is_pointer and not self.array_dims


@dataclass
class FunctionSignature:
    return_type: str
    function_name: str
    arguments: list[ParameterSpec]


def validation_tier_rank(value: str) -> int:
    return VALIDATION_TIERS.get(value, -1)


def infer_effective_validation_tier(
    validation: dict[str, Any],
    default_test_template: str = "",
    default_benchmark_template: str = "",
) -> str:
    if validation.get("validation_tier"):
        return str(validation["validation_tier"])
    test_template = str(validation.get("test_command_template", default_test_template) or "")
    benchmark_template = str(
        validation.get("benchmark_command_template", default_benchmark_template) or ""
    )
    if benchmark_template:
        return "benchmarked"
    if test_template:
        return "differential"
    return "compile_only"


def _normalize_spaces(value: str) -> str:
    return " ".join(value.replace("\n", " ").replace("\t", " ").split())


def _split_args(args_text: str) -> list[str]:
    parts: list[str] = []
    token: list[str] = []
    depth = 0
    for char in args_text:
        if char in "([":
            depth += 1
        elif char in ")]" and depth > 0:
            depth -= 1
        if char == "," and depth == 0:
            item = "".join(token).strip()
            if item:
                parts.append(item)
            token = []
            continue
        token.append(char)
    item = "".join(token).strip()
    if item:
        parts.append(item)
    return parts


def _normalize_array_dim(value: str) -> str:
    tokens = [token for token in value.split() if token not in QUALIFIER_TOKENS]
    normalized = " ".join(tokens).strip()
    return normalized or "1"


def _normalize_base_type(value: str) -> str:
    normalized = _normalize_spaces(value).replace(" *", "*").replace("* ", "*")
    aliases = {
        "__fp16": "_Float16",
        "unsigned": "unsigned int",
        "long int": "long",
        "long long int": "long long",
        "char*": "char *",
        "const char*": "const char *",
        "bool": "_Bool",
    }
    return aliases.get(normalized, normalized)


def _extract_base_type(declaration: str, name: str) -> str:
    stripped = re.sub(r"\[[^\]]*\]", " ", declaration)
    stripped = re.sub(r"\(\s*\*[^)]*\)", " ", stripped)
    stripped = re.sub(rf"\b{re.escape(name)}\b", " ", stripped)
    stripped = stripped.replace("*", " ")
    stripped = stripped.replace("(", " ").replace(")", " ")
    tokens = [token for token in stripped.split() if token not in QUALIFIER_TOKENS]
    return _normalize_base_type(" ".join(tokens))


def _declaration_prefix(declaration: str, name: str) -> str:
    match = re.search(rf"\b{re.escape(name)}\b", declaration)
    if match is None:
        return declaration.split(name, 1)[0]
    return declaration[: match.start()]


def _pointer_depth_for_decl(declaration: str, name: str) -> int:
    prefix = _declaration_prefix(declaration, name)
    return prefix.count("*")


def _split_pointer_type(type_text: str) -> tuple[str, int]:
    normalized = _normalize_spaces(type_text)
    pointer_depth = normalized.count("*")
    base = normalized.replace("*", " ")
    tokens = [token for token in base.split() if token not in QUALIFIER_TOKENS]
    return _normalize_base_type(" ".join(tokens)), pointer_depth


def _pointee_base_type(type_text: str) -> str:
    base, _ = _split_pointer_type(type_text)
    return base


def _pointer_depth(type_text: str) -> int:
    _, pointer_depth = _split_pointer_type(type_text)
    return pointer_depth


def _array_of_pointers(argument: ParameterSpec) -> bool:
    return (
        not argument.is_function_pointer
        and not argument.is_pointer_to_array
        and argument.array_rank > 0
        and argument.pointer_depth > 0
    )


def _pointer_buffer(argument: ParameterSpec) -> bool:
    return (
        not argument.is_function_pointer
        and not argument.is_pointer_to_array
        and argument.array_rank == 0
        and argument.pointer_depth == 1
    )


def _pointer_vector(argument: ParameterSpec) -> bool:
    return (
        not argument.is_function_pointer
        and not argument.is_pointer_to_array
        and argument.array_rank == 0
        and argument.pointer_depth > 1
    )


def _function_pointer_parts(declaration: str, name: str) -> tuple[str, list[str]] | None:
    match = re.search(
        r"^(?P<return_type>.*?)\(\s*\*(?:const\s+|restrict\s+|volatile\s+|static\s+|register\s+)*"
        rf"{re.escape(name)}\s*\)\s*\((?P<args>.*)\)\s*$",
        declaration,
    )
    if match is None:
        return None
    callback_return_type = _normalize_base_type(match.group("return_type"))
    raw_args = _normalize_spaces(match.group("args"))
    if raw_args == "void":
        return callback_return_type, []
    return callback_return_type, _split_args(raw_args)


def _classify_role(name: str) -> str:
    lowered = name.lower()
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    tokens = {token for token in re.split(r"[^A-Za-z0-9]+", snake.lower()) if token}
    if lowered in ROWS_HINTS or tokens & ROWS_HINTS:
        return "rows"
    if lowered in COLS_HINTS or tokens & COLS_HINTS:
        return "cols"
    if lowered in LENGTH_HINTS or tokens & LENGTH_HINTS:
        return "length"
    if lowered.startswith("max") and lowered.endswith(("n", "len", "size", "count")):
        return "named_length"
    if "max" in tokens and tokens & (LENGTH_HINTS | {"degree", "limit", "capacity", "blocks"}):
        return "named_length"
    if lowered.endswith("_len") or lowered.endswith("_size") or lowered.endswith("_count"):
        return "named_length"
    if tokens & {"degree", "limit", "capacity"}:
        return "length"
    if "stride" in lowered or "step" in lowered or lowered in {"lda", "ldb", "ldc", "pitch"}:
        return "stride"
    if lowered in INDEX_HINTS or lowered.endswith("_idx") or lowered.endswith("_index"):
        return "index"
    return "value"


def _parse_parameter_spec(raw_arg: str) -> ParameterSpec | None:
    decl = _normalize_spaces(raw_arg)
    is_const = " const " in f" {decl} " or decl.startswith("const ")

    function_pointer_match = re.search(
        r"\(\s*\*(?:const\s+|restrict\s+|volatile\s+|static\s+|register\s+)*"
        r"(?P<name>[A-Za-z_]\w*)\s*\)\s*\(",
        decl,
    )
    if function_pointer_match:
        name = function_pointer_match.group("name")
        callback_parts = _function_pointer_parts(decl, name)
        if callback_parts is None:
            return None
        callback_return_type, callback_argument_declarations = callback_parts
        return ParameterSpec(
            declaration=decl,
            name=name,
            base_type=_extract_base_type(decl, name),
            is_const=is_const,
            is_pointer=True,
            array_dims=[],
            role=_classify_role(name),
            is_function_pointer=True,
            pointer_depth=1,
            callback_return_type=callback_return_type,
            callback_argument_declarations=callback_argument_declarations,
        )

    pointer_to_array_match = re.search(
        r"\(\s*\*(?:const\s+|restrict\s+|volatile\s+|static\s+|register\s+)*"
        r"(?P<name>[A-Za-z_]\w*)\s*\)\s*(?P<dims>(?:\[[^\]]*\])+)\s*$",
        decl,
    )
    if pointer_to_array_match:
        name = pointer_to_array_match.group("name")
        dims = [
            _normalize_array_dim(item)
            for item in re.findall(r"\[([^\]]*)\]", pointer_to_array_match.group("dims"))
        ]
        return ParameterSpec(
            declaration=decl,
            name=name,
            base_type=_extract_base_type(decl, name),
            is_const=is_const,
            is_pointer=True,
            array_dims=dims,
            role=_classify_role(name),
            is_pointer_to_array=True,
            pointer_depth=1,
        )

    name_match = re.search(r"([A-Za-z_]\w*)\s*(\[[^\]]*\]\s*)*$", decl)
    if not name_match:
        return None
    name = name_match.group(1)
    dims = [_normalize_array_dim(item) for item in re.findall(r"\[([^\]]*)\]", decl)]
    return ParameterSpec(
        declaration=decl,
        name=name,
        base_type=_extract_base_type(decl, name),
        is_const=is_const,
        is_pointer="*" in decl,
        array_dims=dims,
        role=_classify_role(name),
        pointer_depth=_pointer_depth_for_decl(decl, name),
    )


def parse_function_signature(seed_code: str) -> FunctionSignature | None:
    stripped = strip_comments(seed_code)
    match = next(
        (item for item in FUNCTION_RE.finditer(stripped) if is_probable_function_match(item)),
        None,
    )
    if match is None:
        return None
    signature_text = match.group(0).rsplit("{", 1)[0].strip()
    function_name = match.group("name")
    name_index = match.start("name") - match.start(0)
    args_start = signature_text.find("(", name_index)
    args_end = signature_text.rfind(")")
    return_type = _normalize_base_type(signature_text[:name_index].strip())
    args_text = signature_text[args_start + 1 : args_end].strip()
    arguments: list[ParameterSpec] = []
    if args_text and args_text != "void":
        for raw_arg in _split_args(args_text):
            spec = _parse_parameter_spec(raw_arg)
            if spec is None:
                return None
            arguments.append(spec)
    return FunctionSignature(return_type=return_type, function_name=function_name, arguments=arguments)


def _function_body_text(seed_code: str) -> str:
    stripped = strip_comments(seed_code)
    match = next(
        (item for item in FUNCTION_RE.finditer(stripped) if is_probable_function_match(item)),
        None,
    )
    if match is None:
        return stripped
    body_start = stripped.find("{", match.start())
    if body_start == -1:
        return stripped
    depth = 0
    for index in range(body_start, len(stripped)):
        char = stripped[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return stripped[body_start + 1 : index]
    return stripped[body_start + 1 :]


def _loop_constant_bounds(seed_code: str) -> dict[str, int]:
    body = _function_body_text(seed_code)
    bounds: dict[str, int] = {}
    for match in re.finditer(
        r"for\s*\(\s*(?:int\s+)?(?P<name>[A-Za-z_]\w*)\s*=\s*\d+\s*;\s*"
        r"(?P=name)\s*(?:<|<=)\s*(?P<bound>\d+)\s*;",
        body,
    ):
        name = match.group("name")
        bound = int(match.group("bound"))
        if "<=" in match.group(0):
            bound += 1
        bounds[name] = max(bounds.get(name, 0), bound)
    return bounds


def _infer_shape_profile(signature: FunctionSignature) -> str:
    if any(argument.array_rank >= 2 or argument.is_pointer_to_array for argument in signature.arguments):
        return "mat2d_vla"
    roles = {argument.role for argument in signature.arguments}
    if "rows" in roles and "cols" in roles:
        return "mat2d_flat"
    if any(argument.array_rank == 1 for argument in signature.arguments):
        return "fixed_table"
    return "vec1d"


def _infer_type_profile(signature: FunctionSignature) -> str:
    base_types = {signature.return_type} | {argument.base_type for argument in signature.arguments}
    if any(item in FLOAT_BASE_TYPES for item in base_types):
        return "fp_family"
    return "int_family"


def _infer_mutation_profile(signature: FunctionSignature) -> str:
    mutable_buffers = [arg for arg in signature.arguments if not arg.is_const and (arg.is_pointer or arg.array_dims)]
    if not mutable_buffers:
        return "return_only"
    if len(mutable_buffers) == 1:
        return "out_buffer"
    return "mixed_mutation"


def _infer_benchmark_profile(signature: FunctionSignature, shape_profile: str, type_profile: str) -> str:
    if type_profile == "fp_family":
        return "fp_scan"
    if shape_profile == "mat2d_vla":
        return "vla_matrix"
    if shape_profile == "mat2d_flat":
        return "matrix_tile"
    if any(argument.role == "stride" for argument in signature.arguments):
        return "stride_scan"
    return "vec_scan"


def _infer_generator_profile(shape_profile: str, type_profile: str) -> str:
    return f"{shape_profile}_{type_profile}"


def _infer_compare_profile(type_profile: str) -> str:
    return "float_tolerance" if type_profile == "fp_family" else "exact"


def _supported_base_type(base_type: str) -> bool:
    return base_type in SUPPORTED_BASE_TYPES


def _build_arg_roles(signature: FunctionSignature) -> list[dict[str, str]]:
    roles: list[dict[str, str]] = []
    for argument in signature.arguments:
        if argument.is_function_pointer:
            arg_role = "callback"
        elif argument.is_pointer or argument.array_dims:
            if argument.is_const:
                arg_role = "input_buffer"
            else:
                arg_role = "mutable_buffer"
        else:
            arg_role = argument.role
        roles.append({"name": argument.name, "role": arg_role, "type": argument.base_type})
    return roles


def _supported_return_type(return_type: str) -> bool:
    if "*" not in return_type:
        return return_type in SUPPORTED_BASE_TYPES or return_type == "void"
    return _pointer_depth(return_type) == 1


def _supported_argument_type(argument: ParameterSpec) -> bool:
    if argument.is_function_pointer:
        return True
    if argument.base_type == "void":
        return argument.pointer_depth > 0 or argument.is_pointer_to_array
    return _supported_base_type(argument.base_type)


def _unsupported_reason(signature: FunctionSignature) -> str:
    if not _supported_return_type(signature.return_type):
        if "*" in signature.return_type:
            return f"unsupported_return:{signature.return_type}"
        return f"unsupported_return:{signature.return_type}"
    for argument in signature.arguments:
        if not _supported_argument_type(argument):
            return f"unsupported_argument_type:{argument.name}:{argument.base_type}"
        if _array_of_pointers(argument) and argument.array_rank > 1:
            return f"pointer_array_rank_gt_1:{argument.name}"
        if argument.array_rank > 3:
            return f"array_rank_gt_3:{argument.name}"
    return ""


def build_validation_spec(seed_code: str, existing: dict[str, Any] | None = None) -> dict[str, Any]:
    if (
        existing
        and existing.get("template_id") in {"parse_failed", "compile_only_fallback", SIMPLE_FIXED_TEMPLATE_ID}
        and existing.get("template_version") == SIMPLE_FIXED_TEMPLATE_VERSION
    ):
        return dict(existing)

    signature = parse_function_signature(seed_code)
    if signature is None:
        return {
            "template_id": "parse_failed",
            "template_version": SIMPLE_FIXED_TEMPLATE_VERSION,
            "validation_tier": "compile_only",
            "shape_profile": "unknown",
            "type_profile": "unknown",
            "mutation_profile": "unknown",
            "generator_profile": "unknown",
            "compare_profile": "unknown",
            "benchmark_profile": "none",
            "function_name": "unknown_fn",
            "arg_roles": [],
            "unsupported_reason": "parse_failed",
        }

    shape_profile = _infer_shape_profile(signature)
    type_profile = _infer_type_profile(signature)
    mutation_profile = _infer_mutation_profile(signature)
    benchmark_profile = _infer_benchmark_profile(signature, shape_profile, type_profile)
    unsupported_reason = _unsupported_reason(signature)
    supported = not unsupported_reason
    validation_tier = "benchmarked" if supported else "compile_only"

    return {
        "template_id": SIMPLE_FIXED_TEMPLATE_ID if supported else "compile_only_fallback",
        "template_version": SIMPLE_FIXED_TEMPLATE_VERSION,
        "validation_tier": validation_tier,
        "shape_profile": shape_profile,
        "type_profile": type_profile,
        "mutation_profile": mutation_profile,
        "generator_profile": _infer_generator_profile(shape_profile, type_profile),
        "compare_profile": _infer_compare_profile(type_profile),
        "benchmark_profile": benchmark_profile if supported else "none",
        "function_name": signature.function_name,
        "arg_roles": _build_arg_roles(signature),
        "unsupported_reason": unsupported_reason,
    }


def _hashed_seed(sample_id: str) -> int:
    value = 1469598103934665603
    for byte in sample_id.encode("utf-8"):
        value ^= byte
        value *= 1099511628211
        value &= 0xFFFFFFFFFFFFFFFF
    return value


def _render_include_block(headers: list[str], include_rvv_header: bool) -> str:
    merged: list[str] = []
    for header in [*COMMON_HEADERS, *headers]:
        if header and header not in merged:
            merged.append(header)
    if include_rvv_header and "<riscv_vector.h>" not in merged:
        merged.append("<riscv_vector.h>")
    return "\n".join(f"#include {header}" for header in merged)


def _candidate_needs_rvv_header(candidate_code: str) -> bool:
    return bool(
        re.search(
            r"__riscv_|v(bool|int|uint|float)\d|vsetvl|riscv_vector",
            candidate_code,
        )
    )


def _scalar_initializer(argument: ParameterSpec, signature: FunctionSignature) -> str:
    lowered = argument.name.lower()
    if "inf" in lowered:
        if argument.base_type in {"long long", "unsigned long long"}:
            return "1000000LL"
        if argument.base_type in {"long", "unsigned long"}:
            return "1000000L"
        if argument.base_type == "double":
            return "1000000.0"
        if argument.base_type == "float":
            return "1000000.0f"
        if argument.base_type == "_Float16":
            return "(_Float16)1000000.0f"
        return "1000000"
    if argument.role == "rows":
        return "6"
    if argument.role == "cols":
        return "7"
    if argument.role == "length":
        return "24"
    if argument.role == "stride":
        return "3"
    if argument.role == "named_length":
        return "16"
    if argument.role == "index":
        if lowered in {"idx", "pos"} or lowered.endswith("_idx") or lowered.endswith("_index"):
            return "16"
        return "1"
    base_type = argument.base_type
    if base_type == "int":
        return "4"
    if base_type == "short":
        return "(short)4"
    if base_type == "unsigned short":
        return "(unsigned short)4"
    if base_type == "unsigned int":
        return "4U"
    if base_type == "uint32_t":
        return "(uint32_t)4U"
    if base_type == "long":
        return "4L"
    if base_type == "unsigned long":
        return "4UL"
    if base_type == "long long":
        return "4LL"
    if base_type == "unsigned long long":
        return "4ULL"
    if base_type == "unsigned char":
        return "(unsigned char)4"
    if base_type == "char":
        return "(char)rvv_rng_u32(&rng, '0', '9')"
    if base_type == "_Bool":
        return "1"
    if base_type == "float":
        return "4.0f"
    if base_type == "double":
        return "4.0"
    if base_type == "_Float16":
        return "(_Float16)4.0f"
    return "0"


def _named_length_match(argument: ParameterSpec, scalars: dict[str, ParameterSpec]) -> str | None:
    lowered = argument.name.lower()
    for suffix in ("_len", "_size", "_count"):
        candidate = f"{lowered}{suffix}"
        if candidate in scalars:
            return candidate
    singular = lowered[:-1] if lowered.endswith("s") else lowered
    for name in scalars:
        if name.startswith(singular) and name.endswith(("_len", "_size", "_count")):
            return name
    return None


def _flattened_size_expr(signature: FunctionSignature, argument: ParameterSpec) -> str:
    scalar_by_name = {item.name.lower(): item for item in signature.arguments if item.is_scalar}
    dims = {
        item.role: item.name
        for item in signature.arguments
        if item.is_scalar and item.role in {"rows", "cols", "length", "stride", "named_length"}
    }
    if argument.array_dims:
        return " * ".join(argument.array_dims)
    named_length = _named_length_match(argument, scalar_by_name)
    if named_length:
        return scalar_by_name[named_length].name

    lowered = argument.name.lower()
    if "rows" in dims and "cols" in dims:
        stride_name = dims.get("stride", dims["cols"])
        if any(token in lowered for token in POINTER_BUFFER_HINTS):
            return f"{dims['rows']} * ({stride_name}) + 8"
        if any(token in lowered for token in SCALAR_POINTER_HINTS):
            return "1"
        return f"{dims['rows']} * ({stride_name}) + 8"

    if "cols" in dims and "length" in dims:
        if any(token in lowered for token in SCALAR_POINTER_HINTS):
            return "1"
        return f"{dims['cols']} * ({dims['length']}) + 8"

    if "length" in dims:
        if any(token in lowered for token in SCALAR_POINTER_HINTS):
            return "1"
        stride_name = dims.get("stride")
        if stride_name:
            return f"{dims['length']} * ({stride_name}) + 8"
        return f"{dims['length']} + 8"

    if "named_length" in dims:
        if any(token in lowered for token in SCALAR_POINTER_HINTS):
            return "1"
        if "cols" in dims:
            return f"{dims['named_length']} * ({dims['cols']}) + 8"
        return f"{dims['named_length']} * ({dims['named_length']}) + 8"

    return "1"


def _pointer_array_outer_dim(signature: FunctionSignature, argument: ParameterSpec) -> str:
    scalar_roles = {
        item.role: item.name
        for item in signature.arguments
        if item.is_scalar and item.role in {"rows", "cols", "length", "named_length"}
    }
    if "rows" in scalar_roles and "cols" in scalar_roles:
        return _max_size_expr(
            f"{scalar_roles['rows']} * {scalar_roles['cols']}",
            str(DEFAULT_POINTER_ARRAY_OUTER_FLOOR),
        )
    if "rows" in scalar_roles:
        return _max_size_expr(scalar_roles["rows"], str(DEFAULT_POINTER_ARRAY_OUTER_FLOOR))
    if "length" in scalar_roles:
        return _max_size_expr(scalar_roles["length"], str(DEFAULT_POINTER_ARRAY_OUTER_FLOOR))
    if "named_length" in scalar_roles:
        return _max_size_expr(
            scalar_roles["named_length"],
            str(DEFAULT_POINTER_ARRAY_OUTER_FLOOR),
        )
    if argument.array_dims:
        if argument.array_dims[0] == "1" and len(argument.array_dims) > 1:
            return _max_size_expr(argument.array_dims[1], str(DEFAULT_POINTER_ARRAY_OUTER_FLOOR))
        return _max_size_expr(argument.array_dims[0], str(DEFAULT_POINTER_ARRAY_OUTER_FLOOR))
    return str(DEFAULT_POINTER_ARRAY_OUTER_FLOOR)


def _max_size_expr(lhs: str, rhs: str) -> str:
    return f"((({lhs}) > ({rhs})) ? ({lhs}) : ({rhs}))"


def _buffer_floor(signature: FunctionSignature, argument: ParameterSpec) -> str:
    if argument.base_type == "char":
        return str(DEFAULT_CHAR_BUFFER_FLOOR)
    if any(item.role == "stride" for item in signature.arguments):
        return str(DEFAULT_STRIDED_BUFFER_FLOOR)
    return str(DEFAULT_BUFFER_FLOOR)


def _effective_buffer_dims(signature: FunctionSignature, argument: ParameterSpec) -> list[str]:
    if argument.is_pointer_to_array:
        return [_pointer_array_outer_dim(signature, argument), *argument.array_dims]
    if argument.array_dims and argument.array_dims[0] == "1":
        return [_pointer_array_outer_dim(signature, argument), *argument.array_dims[1:]]
    if argument.array_dims:
        return list(argument.array_dims)
    return [_max_size_expr(_flattened_size_expr(signature, argument), _buffer_floor(signature, argument))]


def _buffer_value_initializer(argument: ParameterSpec, signature: FunctionSignature) -> str:
    return _scalar_initializer(
        ParameterSpec(
            declaration="",
            name=argument.name,
            base_type=_storage_base_type(argument),
            is_const=False,
            is_pointer=False,
            array_dims=[],
            role="value",
        ),
        signature,
    )


def _storage_base_type(argument: ParameterSpec) -> str:
    return "unsigned char" if argument.base_type == "void" else argument.base_type


def _decl_dims(dims: list[str]) -> str:
    return "".join(f"[{dim}]" for dim in dims)


def _indexed_expr(base_expr: str, indices: list[str]) -> str:
    return f"{base_expr}{''.join(f'[{index}]' for index in indices)}"


def _indented(lines: list[str], indent_level: int) -> list[str]:
    indent = "    " * indent_level
    return [f"{indent}{line}" for line in lines]


def _nested_loop_lines(
    loop_prefix: str,
    dims: list[str],
    leaf_builder,
    *,
    indent_level: int = 1,
) -> list[str]:
    lines: list[str] = []

    def visit(depth: int, indices: list[str]) -> None:
        indent = "    " * (indent_level + depth)
        if depth == len(dims):
            lines.extend(_indented(leaf_builder(indices), indent_level + depth))
            return
        index_name = f"{loop_prefix}_i{depth}"
        lines.append(f"{indent}for (int {index_name} = 0; {index_name} < ({dims[depth]}); ++{index_name}) {{")
        visit(depth + 1, [*indices, index_name])
        lines.append(f"{indent}}}")

    visit(0, [])
    return lines


def _append_char_terminator(
    lines: list[str],
    base_expr: str,
    dims: list[str],
    *,
    indent_level: int = 1,
    loop_prefix: str = "char_term",
) -> None:
    if not dims or dims[0] == "1":
        return
    if len(dims) == 1:
        lines.extend(_indented([f"{base_expr}[({dims[0]}) - 1] = '\\0';"], indent_level))
        return
    lines.extend(
        _nested_loop_lines(
            loop_prefix,
            dims[:-1],
            lambda indices: [f"{_indexed_expr(base_expr, indices)}[({dims[-1]}) - 1] = '\\0';"],
            indent_level=indent_level,
        )
    )


def _nested_init_lines(
    loop_prefix: str,
    base_expr: str,
    dims: list[str],
    value_expr: str,
    *,
    indent_level: int = 1,
) -> list[str]:
    return _nested_loop_lines(
        loop_prefix,
        dims,
        lambda indices: [f"{_indexed_expr(base_expr, indices)} = {value_expr};"],
        indent_level=indent_level,
    )


def _pointer_array_element_type(argument: ParameterSpec) -> str:
    prefix = _declaration_prefix(argument.declaration, argument.name)
    prefix = re.sub(r"\b(?:restrict|static|register)\b", " ", prefix)
    prefix = _normalize_spaces(prefix)
    if _pointer_vector(argument):
        star_index = prefix.rfind("*")
        if star_index != -1:
            prefix = _normalize_spaces(f"{prefix[:star_index]} {prefix[star_index + 1:]}")
    prefix = re.sub(r"\*\s*(?:const|volatile)\b", "*", prefix)
    prefix = _normalize_spaces(prefix)
    return prefix


def _pointer_array_storage_dims(signature: FunctionSignature, argument: ParameterSpec) -> list[str]:
    outer_dim = argument.array_dims[0] if argument.array_dims else _flattened_size_expr(signature, argument)
    if argument.base_type == "char":
        return [outer_dim, str(POINTER_ARRAY_STRING_WIDTH)]
    if argument.base_type == "void":
        return [outer_dim, str(POINTER_ARRAY_SLOT_BYTES)]
    return [outer_dim]


def _pointer_array_assignment_lines(
    argument: ParameterSpec,
    storage_dims: list[str],
    variant: str,
) -> list[str]:
    outer_dim = storage_dims[0]
    storage_name = f"{argument.name}_storage_{variant}"
    pointer_name = f"{argument.name}_{variant}"
    value_expr = (
        f"{storage_name}[{argument.name}_ptr_i0]"
        if len(storage_dims) >= 2
        else f"&{storage_name}[{argument.name}_ptr_i0]"
    )
    return _nested_loop_lines(
        f"{argument.name}_ptr",
        [outer_dim],
        lambda indices: [f"{pointer_name}[{indices[0]}] = {value_expr};"],
    )


def _pointer_offset_compare_lines(argument: ParameterSpec, outer_dim: str) -> list[str]:
    return _nested_loop_lines(
        f"{argument.name}_off",
        [outer_dim],
        lambda indices: [
            (
                f"if (!rvv_pointer_region_match({argument.name}_ref[{indices[0]}], "
                f"{argument.name}_cand[{indices[0]}], {argument.name}_storage_ref, "
                f"{argument.name}_storage_cand, sizeof({argument.name}_storage_ref))) {{"
            ),
            'fprintf(stderr, "buffer mismatch\\n");',
            "return 1;",
            "}",
        ],
    )


def _storage_declarations(signature: FunctionSignature) -> tuple[list[str], list[str], list[str], list[str]]:
    scalar_lines: list[str] = []
    init_lines: list[str] = []
    reset_lines: list[str] = []
    compare_lines: list[str] = []
    buffer_args = [
        argument
        for argument in signature.arguments
        if not argument.is_scalar and not argument.is_function_pointer
    ]

    for argument in signature.arguments:
        if argument.is_scalar:
            scalar_lines.append(
                f"    {argument.base_type} {argument.name} = {_scalar_initializer(argument, signature)};"
            )
    for argument in buffer_args:
        if _array_of_pointers(argument) or _pointer_vector(argument):
            storage_dims = _pointer_array_storage_dims(signature, argument)
            outer_dim = storage_dims[0]
            storage_decl_dims = _decl_dims(storage_dims)
            storage_base_type = _storage_base_type(argument)
            pointer_element_type = _pointer_array_element_type(argument)
            scalar_lines.append(
                f"    {storage_base_type} {argument.name}_storage_base{storage_decl_dims};"
            )
            scalar_lines.append(
                f"    {storage_base_type} {argument.name}_storage_ref{storage_decl_dims};"
            )
            scalar_lines.append(
                f"    {storage_base_type} {argument.name}_storage_cand{storage_decl_dims};"
            )
            scalar_lines.append(f"    {pointer_element_type} {argument.name}_base[{outer_dim}];")
            scalar_lines.append(f"    {pointer_element_type} {argument.name}_ref[{outer_dim}];")
            scalar_lines.append(f"    {pointer_element_type} {argument.name}_cand[{outer_dim}];")
            init_lines.extend(
                _nested_init_lines(
                    f"{argument.name}_storage",
                    f"{argument.name}_storage_base",
                    storage_dims,
                    _buffer_value_initializer(argument, signature),
                )
            )
            if argument.base_type == "char":
                _append_char_terminator(
                    init_lines,
                    f"{argument.name}_storage_base",
                    storage_dims,
                    loop_prefix=f"{argument.name}_storage_term",
                )
            init_lines.extend(_pointer_array_assignment_lines(argument, storage_dims, "base"))
            reset_lines.append(
                f"    memcpy({argument.name}_storage_ref, {argument.name}_storage_base, sizeof({argument.name}_storage_base));"
            )
            reset_lines.append(
                f"    memcpy({argument.name}_storage_cand, {argument.name}_storage_base, sizeof({argument.name}_storage_base));"
            )
            reset_lines.extend(_pointer_array_assignment_lines(argument, storage_dims, "ref"))
            reset_lines.extend(_pointer_array_assignment_lines(argument, storage_dims, "cand"))
            compare_lines.extend(
                _nested_loop_lines(
                    f"{argument.name}_cmp",
                    storage_dims,
                    lambda indices, argument=argument: _element_compare_lines(
                        _storage_base_type(argument),
                        _indexed_expr(f"{argument.name}_storage_ref", indices),
                        _indexed_expr(f"{argument.name}_storage_cand", indices),
                    ),
                )
            )
            compare_lines.extend(_pointer_offset_compare_lines(argument, outer_dim))
            continue

        dims = _effective_buffer_dims(signature, argument)
        decl_dims = _decl_dims(dims)
        storage_base_type = _storage_base_type(argument)
        scalar_lines.append(f"    {storage_base_type} {argument.name}_base{decl_dims};")
        scalar_lines.append(f"    {storage_base_type} {argument.name}_ref{decl_dims};")
        scalar_lines.append(f"    {storage_base_type} {argument.name}_cand{decl_dims};")
        init_lines.extend(
            _nested_init_lines(
                f"{argument.name}_init",
                f"{argument.name}_base",
                dims,
                _buffer_value_initializer(argument, signature),
            )
        )
        if storage_base_type == "char":
            _append_char_terminator(
                init_lines,
                f"{argument.name}_base",
                dims,
                loop_prefix=f"{argument.name}_term",
            )
        reset_lines.append(
            f"    memcpy({argument.name}_ref, {argument.name}_base, sizeof({argument.name}_base));"
        )
        reset_lines.append(
            f"    memcpy({argument.name}_cand, {argument.name}_base, sizeof({argument.name}_base));"
        )
        compare_lines.extend(
            _nested_loop_lines(
                f"{argument.name}_cmp",
                dims,
                lambda indices, argument=argument: _element_compare_lines(
                    _storage_base_type(argument),
                    _indexed_expr(f"{argument.name}_ref", indices),
                    _indexed_expr(f"{argument.name}_cand", indices),
                ),
            )
        )
    return scalar_lines, init_lines, reset_lines, compare_lines


def _element_compare_lines(base_type: str, lhs: str, rhs: str) -> list[str]:
    if base_type in FLOAT_BASE_TYPES:
        return [
            f"if (!rvv_compare_fp((double){lhs}, (double){rhs}, 1e-5)) {{",
            'fprintf(stderr, "buffer mismatch\\n");',
            "return 1;",
            "}",
        ]
    return [
        f"if ({lhs} != {rhs}) {{",
        'fprintf(stderr, "buffer mismatch\\n");',
        "return 1;",
        "}",
    ]


def _call_arguments(signature: FunctionSignature, variant: str) -> str:
    args: list[str] = []
    for argument in signature.arguments:
        if argument.is_function_pointer:
            args.append(f"rvv_stub_{argument.name}")
        elif argument.is_scalar:
            args.append(argument.name)
        else:
            args.append(f"{argument.name}_{variant}")
    return ", ".join(args)


def _buffer_observable_expr(argument: ParameterSpec, variant: str) -> str:
    base_name = f"{argument.name}_{variant}"
    if _array_of_pointers(argument) or _pointer_vector(argument):
        return f"(unsigned long long)(uintptr_t){base_name}[0]"
    if argument.is_pointer_to_array or argument.array_rank >= 2:
        value_expr = f"{base_name}[0][0]"
    else:
        value_expr = f"{base_name}[0]"
    storage_base_type = _storage_base_type(argument)
    if storage_base_type in FLOAT_BASE_TYPES:
        return f"(unsigned long long)((double){value_expr} * 1000.0)"
    if storage_base_type == "_Bool":
        return f"((unsigned long long)({value_expr} ? 1ULL : 0ULL))"
    if storage_base_type in {"char", "unsigned char"}:
        return f"(unsigned long long)(unsigned char)({value_expr})"
    return f"(unsigned long long)((long long)({value_expr}))"


def _benchmark_sink_lines(
    signature: FunctionSignature,
    sink_name: str,
    variant: str,
) -> tuple[str, str]:
    return_type = signature.return_type
    if return_type == "void":
        observable_argument = next(
            (
                argument
                for argument in signature.arguments
                if not argument.is_scalar and not argument.is_function_pointer and not argument.is_const
            ),
            None,
        )
        if observable_argument is None:
            observable_argument = next(
                (
                    argument
                    for argument in signature.arguments
                    if not argument.is_scalar and not argument.is_function_pointer
                ),
                None,
            )
        return (
            f"    volatile unsigned long long {sink_name} = 0ULL;",
            (
                f"        {sink_name} += {_buffer_observable_expr(observable_argument, variant)};"
                if observable_argument is not None
                else f"        {sink_name} += (unsigned long long)bench_iter;"
            ),
        )
    if "*" in return_type:
        return (
            f"    volatile unsigned long long {sink_name} = 0ULL;",
            f"        {sink_name} += (unsigned long long)(uintptr_t)result;",
        )
    if return_type in FLOAT_BASE_TYPES:
        return (
            f"    volatile double {sink_name} = 0.0;",
            f"        {sink_name} += (double)result;",
        )
    return (
        f"    volatile unsigned long long {sink_name} = 0ULL;",
        f"        {sink_name} += (unsigned long long)result;",
    )


def _prototype_args(signature: FunctionSignature) -> str:
    if not signature.arguments:
        return "void"
    return ", ".join(arg.declaration for arg in signature.arguments)


def _callback_arg_with_name(raw_arg: str, index: int) -> tuple[str, str]:
    decl = _normalize_spaces(raw_arg)
    if decl == "void":
        return "void", ""
    pointer_decl = re.search(r"\(\s*\*\s*(?P<name>[A-Za-z_]\w*)?\s*\)", decl)
    if pointer_decl:
        if pointer_decl.group("name"):
            return decl, pointer_decl.group("name")
        name = f"cb_arg{index}"
        return re.sub(r"\(\s*\*\s*\)", f"(*{name})", decl, count=1), name
    name_match = re.search(r"([A-Za-z_]\w*)\s*(\[[^\]]*\]\s*)*$", decl)
    if name_match:
        candidate_name = name_match.group(1)
        if candidate_name in QUALIFIER_TOKENS:
            candidate_name = ""
        if candidate_name:
            extracted = _extract_base_type(decl, candidate_name)
            if extracted:
                return decl, candidate_name
    name = f"cb_arg{index}"
    return f"{decl} {name}", name


def _callback_arg_mix_expr(declaration: str, name: str) -> str:
    if "*" in declaration or "[" in declaration:
        return "0ULL"
    base_type = _extract_base_type(declaration, name)
    if base_type in FLOAT_BASE_TYPES:
        return f"(unsigned long long)(({name}) * 1000.0)"
    if base_type == "_Bool":
        return f"((unsigned long long)(({name}) ? 1ULL : 0ULL))"
    return f"(unsigned long long)((long long)({name}))"


def _callback_return_lines(argument: ParameterSpec, arg_names: list[str]) -> list[str]:
    if argument.callback_return_type == "void":
        return [f"(void){name};" for name in arg_names] + ["return;"]
    lines = ["unsigned long long mix = 1469598103934665603ULL;"]
    for index, name in enumerate(arg_names):
        lines.append(f"mix ^= {_callback_arg_mix_expr(argument.callback_argument_declarations[index], name)};")
        lines.append("mix *= 1099511628211ULL;")
    return_type = argument.callback_return_type
    if "*" in return_type:
        lines.append(f"return ({return_type})0;")
        return lines
    if return_type in FLOAT_BASE_TYPES:
        lines.append(f"return ({return_type})0;")
        return lines
    if return_type == "_Bool":
        lines.append("return 0;")
        return lines
    lines.append(f"return ({return_type})0;")
    return lines


def _render_callback_stubs(signature: FunctionSignature) -> str:
    blocks: list[str] = []
    for argument in signature.arguments:
        if not argument.is_function_pointer:
            continue
        named_args = [
            _callback_arg_with_name(raw_arg, index)
            for index, raw_arg in enumerate(argument.callback_argument_declarations)
        ]
        filtered_args = [item for item in named_args if item[0] != "void"]
        arg_decls = ", ".join(item[0] for item in filtered_args) or "void"
        arg_names = [item[1] for item in filtered_args]
        body_lines = _callback_return_lines(argument, arg_names)
        block = [
            f"static {argument.callback_return_type} rvv_stub_{argument.name}({arg_decls}) {{",
            *_indented(body_lines, 1),
            "}",
        ]
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def _return_compare_lines(signature: FunctionSignature) -> list[str]:
    if signature.return_type == "void":
        return []
    if "*" in signature.return_type:
        pointee_type = _pointee_base_type(signature.return_type)
        spans: list[tuple[str, str]] = []
        for argument in signature.arguments:
            if argument.is_function_pointer or argument.is_scalar:
                continue
            storage_base_type = _storage_base_type(argument)
            if pointee_type != "void" and storage_base_type != pointee_type:
                continue
            if _array_of_pointers(argument) or _pointer_vector(argument):
                spans.append((f"{argument.name}_storage_ref", f"{argument.name}_storage_cand"))
            else:
                spans.append((f"{argument.name}_ref", f"{argument.name}_cand"))
        lines = [
            "    if (reference_result == 0 || candidate_result == 0) {",
            "        if (reference_result != candidate_result) {",
            '            fprintf(stderr, "return mismatch\\n");',
            "            return 1;",
            "        }",
            "    } else {",
            "        int return_pointer_matched = 0;",
        ]
        for ref_span, cand_span in spans:
            lines.extend(
                [
                    (
                        "        if (!return_pointer_matched && rvv_pointer_region_match("
                        f"reference_result, candidate_result, {ref_span}, {cand_span}, sizeof({ref_span}))) {{"
                    ),
                    "            return_pointer_matched = 1;",
                    "        }",
                ]
            )
        if pointee_type == "char":
            lines.extend(
                [
                    (
                        "        if (!return_pointer_matched && strncmp((const char *)reference_result, "
                        f"(const char *)candidate_result, {RETURN_POINTER_FALLBACK_CHARS}) == 0) {{"
                    ),
                    "            return_pointer_matched = 1;",
                    "        }",
                ]
            )
        lines.extend(
            [
                "        if (!return_pointer_matched) {",
                '            fprintf(stderr, "return mismatch\\n");',
                "            return 1;",
                "        }",
                "    }",
            ]
        )
        return lines
    if signature.return_type in FLOAT_BASE_TYPES:
        return [
            "    if (!rvv_compare_fp((double)reference_result, (double)candidate_result, 1e-5)) {",
            '        fprintf(stderr, "return mismatch\\n");',
            "        return 1;",
            "    }",
        ]
    return [
        "    if (reference_result != candidate_result) {",
        '        fprintf(stderr, "return mismatch\\n");',
        "        return 1;",
        "    }",
    ]


def render_validation_driver(validation: dict[str, Any], seed_code: str) -> str:
    signature = parse_function_signature(seed_code)
    if signature is None:
        raise ValueError("unable to parse seed signature for validation driver")

    scalar_lines, init_lines, reset_lines, compare_lines = _storage_declarations(signature)
    compare_lines.extend(_return_compare_lines(signature))
    reference_call = _call_arguments(signature, "ref")
    candidate_call = _call_arguments(signature, "cand")
    reference_sink_decl, reference_sink_use = _benchmark_sink_lines(
        signature,
        "reference_sink",
        "ref",
    )
    candidate_sink_decl, candidate_sink_use = _benchmark_sink_lines(
        signature,
        "candidate_sink",
        "cand",
    )
    callback_stubs = _render_callback_stubs(signature)
    return_decl = ""
    if signature.return_type != "void":
        return_decl = (
            f"    {signature.return_type} reference_result;\n"
            f"    {signature.return_type} candidate_result;\n"
        )

    reference_invoke = (
        f"    reference_result = rvv_reference_impl({reference_call});"
        if signature.return_type != "void"
        else f"    rvv_reference_impl({reference_call});"
    )
    candidate_invoke = (
        f"    candidate_result = rvv_candidate_impl({candidate_call});"
        if signature.return_type != "void"
        else f"    rvv_candidate_impl({candidate_call});"
    )
    reference_benchmark_invoke = (
        f"            {signature.return_type} reference_result_value = rvv_reference_impl({reference_call});\n"
        f"        {reference_sink_use.replace('result', 'reference_result_value')}"
        if signature.return_type != "void"
        else f"        rvv_reference_impl({reference_call});\n{reference_sink_use}"
    )
    candidate_benchmark_invoke = (
        f"            {signature.return_type} candidate_result_value = rvv_candidate_impl({candidate_call});\n"
        f"        {candidate_sink_use.replace('result', 'candidate_result_value')}"
        if signature.return_type != "void"
        else f"        rvv_candidate_impl({candidate_call});\n{candidate_sink_use}"
    )

    return f"""#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "validation_runtime.h"

{signature.return_type} rvv_reference_impl({_prototype_args(signature)});
{signature.return_type} rvv_candidate_impl({_prototype_args(signature)});

static int rvv_compare_fp(double lhs, double rhs, double tol) {{
    double diff = fabs(lhs - rhs);
    double scale = fabs(lhs) > fabs(rhs) ? fabs(lhs) : fabs(rhs);
    if (scale < 1.0) {{
        scale = 1.0;
    }}
    return diff <= tol * scale;
}}

static int rvv_pointer_region_match(
    const void *reference_ptr,
    const void *candidate_ptr,
    const void *reference_base,
    const void *candidate_base,
    size_t span_bytes
) {{
    if (reference_ptr == 0 || candidate_ptr == 0) {{
        return reference_ptr == candidate_ptr;
    }}
    const unsigned char *reference_bytes = (const unsigned char *)reference_ptr;
    const unsigned char *candidate_bytes = (const unsigned char *)candidate_ptr;
    const unsigned char *reference_origin = (const unsigned char *)reference_base;
    const unsigned char *candidate_origin = (const unsigned char *)candidate_base;
    if (reference_bytes < reference_origin || reference_bytes > reference_origin + span_bytes) {{
        return 0;
    }}
    if (candidate_bytes < candidate_origin || candidate_bytes > candidate_origin + span_bytes) {{
        return 0;
    }}
    return (size_t)(reference_bytes - reference_origin) == (size_t)(candidate_bytes - candidate_origin);
}}

{callback_stubs}

static int rvv_run_test(void) {{
    rvv_rng_state rng;
    rvv_rng_seed(&rng, {_hashed_seed(validation.get("function_name", signature.function_name))}ULL);
{chr(10).join(scalar_lines)}
{return_decl}{chr(10).join(init_lines)}
{chr(10).join(reset_lines)}
{reference_invoke}
{candidate_invoke}
{chr(10).join(compare_lines)}
    return 0;
}}

static int rvv_run_benchmark(void) {{
    rvv_rng_state rng;
    rvv_rng_seed(&rng, {_hashed_seed(validation.get("function_name", signature.function_name)) ^ 0xABCDEF1234567890}ULL);
{chr(10).join(scalar_lines)}
{chr(10).join(init_lines)}
{reference_sink_decl}
{candidate_sink_decl}
    int rvv_repeat_count = 32;
    uint64_t reference_elapsed = 0ULL;
    uint64_t candidate_elapsed = 0ULL;
    for (;;) {{
        reference_elapsed = 0ULL;
        candidate_elapsed = 0ULL;
        for (int bench_iter = 0; bench_iter < rvv_repeat_count; ++bench_iter) {{
            if ((bench_iter & 1) == 0) {{
{chr(10).join(reset_lines)}
                uint64_t reference_started = rvv_now_ns();
{reference_benchmark_invoke}
                reference_elapsed += rvv_now_ns() - reference_started;
{chr(10).join(reset_lines)}
                uint64_t candidate_started = rvv_now_ns();
{candidate_benchmark_invoke}
                candidate_elapsed += rvv_now_ns() - candidate_started;
            }} else {{
{chr(10).join(reset_lines)}
                uint64_t candidate_started = rvv_now_ns();
{candidate_benchmark_invoke}
                candidate_elapsed += rvv_now_ns() - candidate_started;
{chr(10).join(reset_lines)}
                uint64_t reference_started = rvv_now_ns();
{reference_benchmark_invoke}
                reference_elapsed += rvv_now_ns() - reference_started;
            }}
        }}
        if ((reference_elapsed + candidate_elapsed) >= 50000000ULL || rvv_repeat_count >= (1 << 22)) {{
            break;
        }}
        rvv_repeat_count *= 2;
    }}
    double ratio = reference_elapsed ? ((double)candidate_elapsed / (double)reference_elapsed) : 0.0;
    printf("reference_cycles=%llu\\n", (unsigned long long)reference_elapsed);
    printf("candidate_cycles=%llu\\n", (unsigned long long)candidate_elapsed);
    printf("ratio=%.6f\\n", ratio);
    (void)reference_sink;
    (void)candidate_sink;
    return 0;
}}

int main(int argc, char **argv) {{
    if (argc > 2 && strcmp(argv[1], "--mode") == 0 && strcmp(argv[2], "benchmark") == 0) {{
        return rvv_run_benchmark();
    }}
    return rvv_run_test();
}}
"""


def _render_wrapper(
    function_name: str,
    include_block: str,
    source_name: str,
    renamed_name: str,
) -> str:
    return (
        f"{include_block}\n\n"
        f"#define {function_name} {renamed_name}\n"
        f'#include "{source_name}"\n'
        f"#undef {function_name}\n"
    )


def materialize_validation(
    config: ProjectConfig,
    validation: dict[str, Any],
    seed_code: str,
    headers: list[str],
    candidate_code: str,
) -> dict[str, Any]:
    materialized = (
        build_validation_spec(seed_code, validation)
        if validation.get("template_id") not in {"parse_failed", "compile_only_fallback", SIMPLE_FIXED_TEMPLATE_ID}
        else dict(validation)
    )
    tier = infer_effective_validation_tier(
        materialized,
        config.remote.test_command_template,
        config.remote.benchmark_command_template,
    )
    materialized["validation_tier"] = tier

    function_name = str(materialized.get("function_name") or "unknown_fn")
    candidate_includes = _render_include_block(headers, _candidate_needs_rvv_header(candidate_code))
    reference_includes = _render_include_block(headers, False)
    inline_files = {
        "candidate_unit.c": _render_wrapper(
            function_name, candidate_includes, "candidate.c", "rvv_candidate_impl"
        ),
        "reference_unit.c": _render_wrapper(
            function_name, reference_includes, "reference.c", "rvv_reference_impl"
        ),
    }

    support_files: list[str] = []
    support_root = config.root_dir / "data" / "validation" / "templates" / "support"
    runtime_h = support_root / "validation_runtime.h"
    runtime_c = support_root / "validation_runtime.c"
    if runtime_h.exists() and runtime_c.exists():
        support_files = [
            *support_files,
            str(runtime_h.relative_to(config.root_dir)),
            str(runtime_c.relative_to(config.root_dir)),
        ]
    else:
        inline_files["validation_runtime.h"] = VALIDATION_RUNTIME_H
        inline_files["validation_runtime.c"] = VALIDATION_RUNTIME_C

    if tier != "compile_only":
        inline_files["validation_driver.c"] = render_validation_driver(materialized, seed_code)
        materialized.setdefault(
            "compile_command_template",
            "gcc -O3 {march} {mabi} -std=c11 -I. candidate_unit.c reference_unit.c validation_driver.c validation_runtime.c -lm -o {binary_path}",
        )
        materialized.setdefault("test_command_template", "./candidate.bin --mode test")
        if tier == "benchmarked":
            materialized.setdefault("benchmark_command_template", "./candidate.bin --mode benchmark")
        else:
            materialized.setdefault("benchmark_command_template", "")
    else:
        materialized.setdefault(
            "compile_command_template",
            "gcc -O3 {march} {mabi} -std=c11 -I. -c candidate_unit.c -o {object_path}",
        )
        materialized.setdefault("test_command_template", "")
        materialized.setdefault("benchmark_command_template", "")

    materialized["support_files"] = support_files
    materialized["inline_files"] = inline_files
    return materialized


def _iter_raw_seed_files(raw_dir: Path, raw_subdir: str = "all") -> list[Path]:
    if raw_subdir == "all":
        roots = [raw_dir]
    else:
        roots = [raw_dir / raw_subdir]
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        files.extend(path for path in root.rglob("*") if path.is_file())
    return sorted(files)


def _load_payloads(raw_path: Path) -> tuple[str, list[dict[str, Any]]]:
    if raw_path.name.endswith(".meta.json"):
        return "skip", []
    if raw_path.suffix == ".jsonl":
        return "jsonl", read_jsonl(raw_path)
    if raw_path.suffix == ".json":
        payload = read_json(raw_path)
        if isinstance(payload, list):
            return "json", payload
        return "json", [payload]
    if raw_path.suffix == ".c":
        meta_path = raw_path.with_suffix(raw_path.suffix + ".meta.json")
        payload = read_json(meta_path) if meta_path.exists() else {}
        payload["seed_code"] = raw_path.read_text(encoding="utf-8")
        payload["__meta_path"] = str(meta_path)
        return "c_meta", [payload]
    return "skip", []


def _write_payloads(raw_path: Path, kind: str, payloads: list[dict[str, Any]]) -> None:
    if kind == "jsonl":
        write_jsonl_atomic(raw_path, payloads)
    elif kind == "json":
        if raw_path.exists():
            original = read_json(raw_path)
            if isinstance(original, list):
                from rvv_sft.io_utils import write_json_atomic

                write_json_atomic(raw_path, payloads)
            else:
                from rvv_sft.io_utils import write_json_atomic

                write_json_atomic(raw_path, payloads[0])
    elif kind == "c_meta":
        from rvv_sft.io_utils import write_json_atomic

        payload = dict(payloads[0])
        meta_path = Path(str(payload.pop("__meta_path")))
        payload.pop("seed_code", None)
        write_json_atomic(meta_path, payload)


def attach_validation_templates(
    config: ProjectConfig,
    force: bool = False,
    raw_subdir: str = "all",
) -> dict[str, Any]:
    updated_records = 0
    skipped_existing = 0
    processed = 0
    template_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {}
    uncovered_sample_ids: list[str] = []

    for raw_path in _iter_raw_seed_files(config.paths.raw_seed_dir, raw_subdir=raw_subdir):
        kind, payloads = _load_payloads(raw_path)
        if not payloads:
            continue
        changed = False
        for payload in payloads:
            seed_code = str(payload.get("seed_code") or payload.get("code") or "").strip()
            if not seed_code:
                continue
            processed += 1
            existing = dict(payload.get("validation", {}))
            if (
                existing
                and not force
                and existing.get("template_version") == SIMPLE_FIXED_TEMPLATE_VERSION
                and existing.get("template_id")
                in {"parse_failed", "compile_only_fallback", SIMPLE_FIXED_TEMPLATE_ID}
            ):
                spec = existing
                skipped_existing += 1
            else:
                spec = build_validation_spec(seed_code, None if force else existing)
                payload["validation"] = spec
                updated_records += 1
                changed = True

            template_id = str(spec.get("template_id", "custom"))
            tier = infer_effective_validation_tier(spec)
            template_counts[template_id] = template_counts.get(template_id, 0) + 1
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
            if validation_tier_rank(tier) < validation_tier_rank("differential"):
                uncovered_sample_ids.append(str(payload.get("sample_id", raw_path.stem)))
        if changed:
            _write_payloads(raw_path, kind, payloads)

    coverage_payload = {
        "raw_subdir": raw_subdir,
        "processed_count": processed,
        "updated_count": updated_records,
        "skipped_existing_count": skipped_existing,
        "template_counts": template_counts,
        "validation_tier_counts": tier_counts,
        "uncovered_count": len(uncovered_sample_ids),
        "uncovered_sample_ids": uncovered_sample_ids,
    }
    write_json_atomic(config.paths.artifact_dir / VALIDATION_COVERAGE_REPORT, coverage_payload)
    return coverage_payload
