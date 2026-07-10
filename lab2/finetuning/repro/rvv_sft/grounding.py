from __future__ import annotations

import base64
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
import re
import shlex
from typing import Any

from rvv_sft.config import ProjectConfig
from rvv_sft.io_utils import (
    FUNCTION_RE,
    extract_first_function,
    is_probable_function_match,
    read_json,
    read_jsonl,
    strip_markdown_fences,
    write_json_atomic,
    write_jsonl_atomic,
)
from rvv_sft.models import CandidateRecord, SeedRecord
from rvv_sft.prompts import prompt_profile_intrinsic_whitelist
from rvv_sft.remote import RemoteRunner, create_remote_runner
from rvv_sft.validation_templates import parse_function_signature


RVV_SYMBOL_RE = re.compile(r"\b__riscv_[A-Za-z0-9_]+\b")
VECTOR_TYPE_RE = re.compile(r"\bv(?:bool|int|uint|float)[A-Za-z0-9_]*_t\b")
QUALIFIER_PREFIX_RE = re.compile(
    r"^\s*(?:(?:__attribute__\s*\(\([^)]+\)\)\s*)|(?:static|inline|__inline__|extern)\s+)+",
    re.MULTILINE,
)
FUNCTION_RENAME_SUFFIXES = ("_rvv", "_vectorized", "_vec", "_intrinsic")
HEADER_PROTOTYPE_RE = re.compile(
    r"(?P<return_type>[A-Za-z_][\w\s\*]*?)\s+"
    r"(?P<name>__riscv_[A-Za-z0-9_]+)\s*\((?P<arguments>[^;{}]*)\)\s*$",
    re.MULTILINE,
)
PROTOTYPE_VECTOR_TYPE_RE = re.compile(r"\b(v(?:bool|int|uint|float)[A-Za-z0-9_]*_t)\b")
ALIGNMENT_ROOT_DIR = "rvv_alignment"
DEFAULT_EVAL_LIMITS = {
    "compile_pass_rate": 0.20,
    "hallucinated_intrinsic_rate": 0.05,
    "signature_mismatch_rate": 0.10,
    "non_function_output_rate": 0.02,
    "samples_with_two_compile_pass_rate": 0.80,
}
REMOTE_GCC_PROBE_START = "__RVV_GCC_PROBE_START__"
REMOTE_GCC_PROBE_END = "__RVV_GCC_PROBE_END__"
REMOTE_HEADER_PATH_START = "__RVV_HEADER_PATH_START__"
REMOTE_HEADER_PATH_END = "__RVV_HEADER_PATH_END__"
REMOTE_HEADER_B64_START = "__RVV_HEADER_B64_START__"
REMOTE_HEADER_B64_END = "__RVV_HEADER_B64_END__"
READY_FOR_VERIFICATION_STAGE = "ready_for_verification"
REPAIR_FAILURE_PRIORITY = {
    "semantic_bug": 0,
    "hallucinated_intrinsic": 1,
    "masked_signature_error": 2,
    "type_or_lmul_mismatch": 3,
    "no __riscv_* intrinsic detected": 4,
    "compile_fail": 5,
    "signature_mismatch": 6,
    "missing_rvv_intrinsic": 7,
    "non_function_output": 8,
    "no_output": 9,
}


def _builtin_intrinsic_entries() -> list[dict[str, Any]]:
    entries = [
        (
            "size_t __riscv_vsetvl_e32m1(size_t avl);",
            ("vec1d_int", "vec1d_fp", "mat2d_int", "mat2d_fp", "stride_or_mixed_mutation"),
            "setvl",
        ),
        (
            "vint32m1_t __riscv_vle32_v_i32m1(const int32_t *base, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "load",
        ),
        (
            "void __riscv_vse32_v_i32m1(int32_t *base, vint32m1_t value, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "store",
        ),
        (
            "vint32m1_t __riscv_vadd_vv_i32m1(vint32m1_t lhs, vint32m1_t rhs, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "alu",
        ),
        (
            "vint32m1_t __riscv_vadd_vx_i32m1(vint32m1_t lhs, int32_t rhs, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "alu",
        ),
        (
            "vint32m1_t __riscv_vsub_vx_i32m1(vint32m1_t lhs, int32_t rhs, size_t vl);",
            ("vec1d_int", "stride_or_mixed_mutation"),
            "alu",
        ),
        (
            "vint32m1_t __riscv_vmul_vx_i32m1(vint32m1_t lhs, int32_t rhs, size_t vl);",
            ("vec1d_int", "mat2d_int"),
            "alu",
        ),
        (
            "vint32m1_t __riscv_vmv_v_x_i32m1(int32_t value, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "construct",
        ),
        (
            "vint32m1_t __riscv_vredsum_vs_i32m1_i32m1(vint32m1_t vector, vint32m1_t acc, size_t vl);",
            ("vec1d_int", "mat2d_int"),
            "reduction",
        ),
        (
            "vfloat32m1_t __riscv_vle32_v_f32m1(const float *base, size_t vl);",
            ("vec1d_fp", "mat2d_fp", "stride_or_mixed_mutation"),
            "load",
        ),
        (
            "void __riscv_vse32_v_f32m1(float *base, vfloat32m1_t value, size_t vl);",
            ("vec1d_fp", "mat2d_fp", "stride_or_mixed_mutation"),
            "store",
        ),
        (
            "vfloat32m1_t __riscv_vfadd_vv_f32m1(vfloat32m1_t lhs, vfloat32m1_t rhs, size_t vl);",
            ("vec1d_fp", "mat2d_fp", "stride_or_mixed_mutation"),
            "alu",
        ),
        (
            "vfloat32m1_t __riscv_vfadd_vf_f32m1(vfloat32m1_t lhs, float rhs, size_t vl);",
            ("vec1d_fp", "mat2d_fp", "stride_or_mixed_mutation"),
            "alu",
        ),
        (
            "vfloat32m1_t __riscv_vfmul_vf_f32m1(vfloat32m1_t lhs, float rhs, size_t vl);",
            ("vec1d_fp", "mat2d_fp"),
            "alu",
        ),
        (
            "vfloat32m1_t __riscv_vfmacc_vf_f32m1(vfloat32m1_t acc, float scalar, vfloat32m1_t value, size_t vl);",
            ("vec1d_fp", "mat2d_fp"),
            "fma",
        ),
        (
            "vfloat32m1_t __riscv_vfredusum_vs_f32m1_f32m1(vfloat32m1_t vector, vfloat32m1_t acc, size_t vl);",
            ("vec1d_fp", "mat2d_fp"),
            "reduction",
        ),
        (
            "vfloat32m1_t __riscv_vlse32_v_f32m1(const float *base, ptrdiff_t stride, size_t vl);",
            ("stride_or_mixed_mutation",),
            "strided_load",
        ),
        (
            "void __riscv_vsse32_v_f32m1(float *base, ptrdiff_t stride, vfloat32m1_t value, size_t vl);",
            ("stride_or_mixed_mutation",),
            "strided_store",
        ),
        (
            "vint64m1_t __riscv_vle64_v_i64m1(const int64_t *base, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "load",
        ),
        (
            "void __riscv_vse64_v_i64m1(int64_t *base, vint64m1_t value, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "store",
        ),
        (
            "vint64m1_t __riscv_vadd_vv_i64m1(vint64m1_t lhs, vint64m1_t rhs, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "alu",
        ),
        (
            "vint64m1_t __riscv_vadd_vx_i64m1(vint64m1_t lhs, int64_t rhs, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "alu",
        ),
        (
            "vint64m1_t __riscv_vmv_v_x_i64m1(int64_t value, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "construct",
        ),
        (
            "vint64m1_t __riscv_vredsum_vs_i64m1_i64m1(vint64m1_t vector, vint64m1_t acc, size_t vl);",
            ("vec1d_int", "mat2d_int", "stride_or_mixed_mutation"),
            "reduction",
        ),
        (
            "vint64m1_t __riscv_vlse64_v_i64m1(const int64_t *base, ptrdiff_t stride, size_t vl);",
            ("stride_or_mixed_mutation",),
            "strided_load",
        ),
        (
            "void __riscv_vsse64_v_i64m1(int64_t *base, ptrdiff_t stride, vint64m1_t value, size_t vl);",
            ("stride_or_mixed_mutation",),
            "strided_store",
        ),
        (
            "vint32m1_t __riscv_vlse32_v_i32m1(const int32_t *base, ptrdiff_t stride, size_t vl);",
            ("stride_or_mixed_mutation",),
            "strided_load",
        ),
        (
            "void __riscv_vsse32_v_i32m1(int32_t *base, ptrdiff_t stride, vint32m1_t value, size_t vl);",
            ("stride_or_mixed_mutation",),
            "strided_store",
        ),
        (
            "vbool32_t __riscv_vmsgt_vx_i32m1_b32(vint32m1_t lhs, int32_t rhs, size_t vl);",
            ("stride_or_mixed_mutation",),
            "compare",
        ),
        (
            "vint32m1_t __riscv_vmerge_vxm_i32m1(vint32m1_t lhs, int32_t rhs, vbool32_t mask, size_t vl);",
            ("stride_or_mixed_mutation",),
            "mask",
        ),
    ]
    return [
        _prototype_entry(prototype=prototype, profiles=list(profiles), category=category)
        for prototype, profiles, category in entries
    ]


def _builtin_examples() -> list[dict[str, Any]]:
    return [
        {
            "id": "official_style_vec1d_int_add",
            "profile": "vec1d_int",
            "title": "Contiguous int32 add main loop",
            "source": "rvv-intrinsic-doc inspired add",
            "source_url": "https://raw.githubusercontent.com/riscv-non-isa/rvv-intrinsic-doc/main/examples/rvv_memcpy.c",
            "scalar_code": (
                "void add_i32(const int *a, const int *b, int *out, int n)\n"
                "{\n"
                "    for (int i = 0; i < n; ++i) {\n"
                "        out[i] = a[i] + b[i];\n"
                "    }\n"
                "}\n"
            ),
            "rvv_code": (
                "void add_i32(const int *a, const int *b, int *out, int n)\n"
                "{\n"
                "    for (int i = 0; i < n; ) {\n"
                "        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));\n"
                "        vint32m1_t va = __riscv_vle32_v_i32m1(a + i, vl);\n"
                "        vint32m1_t vb = __riscv_vle32_v_i32m1(b + i, vl);\n"
                "        vint32m1_t vc = __riscv_vadd_vv_i32m1(va, vb, vl);\n"
                "        __riscv_vse32_v_i32m1(out + i, vc, vl);\n"
                "        i += (int)vl;\n"
                "    }\n"
                "}\n"
            ),
        },
        {
            "id": "official_style_vec1d_fp_saxpy",
            "profile": "vec1d_fp",
            "title": "Contiguous float saxpy main loop",
            "source": "rvv-intrinsic-doc inspired saxpy",
            "source_url": "https://raw.githubusercontent.com/riscv-non-isa/rvv-intrinsic-doc/main/examples/rvv_saxpy.c",
            "scalar_code": (
                "void saxpy_f32(float a, const float *x, float *y, int n)\n"
                "{\n"
                "    for (int i = 0; i < n; ++i) {\n"
                "        y[i] = a * x[i] + y[i];\n"
                "    }\n"
                "}\n"
            ),
            "rvv_code": (
                "void saxpy_f32(float a, const float *x, float *y, int n)\n"
                "{\n"
                "    for (int i = 0; i < n; ) {\n"
                "        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));\n"
                "        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);\n"
                "        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);\n"
                "        vfloat32m1_t vout = __riscv_vfmacc_vf_f32m1(vy, a, vx, vl);\n"
                "        __riscv_vse32_v_f32m1(y + i, vout, vl);\n"
                "        i += (int)vl;\n"
                "    }\n"
                "}\n"
            ),
        },
        {
            "id": "official_style_stride_threshold_update",
            "profile": "stride_or_mixed_mutation",
            "title": "Strided threshold update with scalar control and vector data path",
            "source": "rvv-intrinsic-doc inspired strided loop",
            "source_url": "https://raw.githubusercontent.com/riscv-non-isa/rvv-intrinsic-doc/main/examples/rvv_reduce.c",
            "scalar_code": (
                "void decay_strided(int *samples, int stride, int n, int delta)\n"
                "{\n"
                "    for (int i = 0; i < n; ++i) {\n"
                "        int idx = i * stride;\n"
                "        samples[idx] = samples[idx] > delta ? samples[idx] - delta : 0;\n"
                "    }\n"
                "}\n"
            ),
            "rvv_code": (
                "void decay_strided(int *samples, int stride, int n, int delta)\n"
                "{\n"
                "    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);\n"
                "    for (int i = 0; i < n; ) {\n"
                "        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));\n"
                "        vint32m1_t vs = __riscv_vlse32_v_i32m1(samples + i * stride, byte_stride, vl);\n"
                "        vbool32_t mask = __riscv_vmsgt_vx_i32m1_b32(vs, delta, vl);\n"
                "        vint32m1_t decayed = __riscv_vsub_vx_i32m1(vs, delta, vl);\n"
                "        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);\n"
                "        vint32m1_t merged = __riscv_vmerge_vxm_i32m1(decayed, 0, mask, vl);\n"
                "        (void)zeros;\n"
                "        __riscv_vsse32_v_i32m1(samples + i * stride, byte_stride, merged, vl);\n"
                "        i += (int)vl;\n"
                "    }\n"
                "}\n"
            ),
        },
    ]


def _prototype_entry(prototype: str, profiles: list[str], category: str) -> dict[str, Any]:
    normalized = " ".join(prototype.split())
    match = HEADER_PROTOTYPE_RE.match(normalized.rstrip(";"))
    if match is None:
        raise ValueError(f"unable to parse prototype: {prototype}")
    arguments = [part.strip() for part in match.group("arguments").split(",") if part.strip()]
    types = sorted(
        {
            *PROTOTYPE_VECTOR_TYPE_RE.findall(match.group("return_type")),
            *[item for argument in arguments for item in PROTOTYPE_VECTOR_TYPE_RE.findall(argument)],
        }
    )
    return {
        "name": match.group("name"),
        "prototype": normalized,
        "return_type": match.group("return_type").strip(),
        "arguments": arguments,
        "profiles": profiles,
        "category": category,
        "vector_types": types,
    }


def builtin_rvv_api_kb() -> dict[str, Any]:
    intrinsics = _builtin_intrinsic_entries()
    vector_types = sorted(
        {
            vector_type
            for entry in intrinsics
            for vector_type in entry.get("vector_types", [])
        }
    )
    return {
        "version": "builtin_fallback_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "builtin_fallback",
        "intrinsics": intrinsics,
        "vector_types": vector_types,
        "examples": _builtin_examples(),
    }


def _artifact_output_path(root: Path, subdir: str, filename: str) -> Path:
    return root / "artifacts" / subdir / filename


def _default_remote_kb_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _kb_data_root(config: ProjectConfig) -> Path:
    return config.root_dir / "data" / "rvv_api_kb"


def _default_remote_kb_output_path(config: ProjectConfig, run_id: str) -> Path:
    return _kb_data_root(config) / f"remote_{run_id}.json"


def _default_remote_header_snapshot_path(config: ProjectConfig, run_id: str) -> Path:
    return _kb_data_root(config) / "remote_headers" / run_id / "riscv_vector.h"


def _extract_marker_block(text: str, start_marker: str, end_marker: str) -> str:
    start_index = text.find(start_marker)
    if start_index < 0:
        return ""
    start_index += len(start_marker)
    end_index = text.find(end_marker, start_index)
    if end_index < 0:
        return ""
    return text[start_index:end_index].strip()


def _remote_header_probe_script(config: ProjectConfig) -> str:
    march = shlex.quote(config.remote.march)
    mabi = shlex.quote(config.remote.mabi)
    return f"""#!/usr/bin/env bash
set -euo pipefail

march={march}
mabi={mabi}
probe_output="$(printf '\\n' | gcc "$march" "$mabi" -E -Wp,-v -x c - 2>&1 >/dev/null || true)"
if ! printf '%s\\n' "$probe_output" | grep -q "search starts here"; then
  probe_output="$(printf '\\n' | gcc -E -Wp,-v -x c - 2>&1 >/dev/null || true)"
fi

printf '%s\\n' "{REMOTE_GCC_PROBE_START}"
printf '%s\\n' "$probe_output"
printf '%s\\n' "{REMOTE_GCC_PROBE_END}"

header_path=""
include_dirs="$(
  printf '%s\\n' "$probe_output" | awk '
    /#include <...> search starts here:/ {{ capture=1; next }}
    /End of search list./ {{ capture=0 }}
    capture {{
      gsub(/^[[:space:]]+/, "", $0)
      gsub(/[[:space:]]+$/, "", $0)
      if (length($0)) print $0
    }}
  '
)"
while IFS= read -r dir; do
  [ -n "$dir" ] || continue
  if [ -f "$dir/riscv_vector.h" ]; then
    header_path="$dir/riscv_vector.h"
    break
  fi
done <<EOF
$include_dirs
EOF

if [ -z "$header_path" ]; then
  for candidate in \
    /usr/lib/gcc/*/*/include/riscv_vector.h \
    /usr/local/lib/gcc/*/*/include/riscv_vector.h \
    /usr/local/include/riscv_vector.h \
    /usr/include/riscv_vector.h
  do
    if [ -f "$candidate" ]; then
      header_path="$candidate"
      break
    fi
  done
fi

printf '%s\\n' "{REMOTE_HEADER_PATH_START}"
printf '%s\\n' "$header_path"
printf '%s\\n' "{REMOTE_HEADER_PATH_END}"

if [ -z "$header_path" ]; then
  printf '%s\\n' "{REMOTE_HEADER_B64_START}"
  printf '\\n'
  printf '%s\\n' "{REMOTE_HEADER_B64_END}"
  exit 17
fi

printf '%s\\n' "{REMOTE_HEADER_B64_START}"
base64 "$header_path" | tr -d '\\n'
printf '\\n'
printf '%s\\n' "{REMOTE_HEADER_B64_END}"
"""


def _fetch_remote_rvv_header(
    config: ProjectConfig,
    *,
    runner: RemoteRunner,
    run_id: str,
) -> dict[str, Any]:
    result = runner.run_job(
        session_name=f"rvv_api_kb_{run_id}",
        files={},
        script_text=_remote_header_probe_script(config),
        timeout_s=max(60, config.remote.compile_timeout_s),
    )
    probe_output = _extract_marker_block(result.stdout, REMOTE_GCC_PROBE_START, REMOTE_GCC_PROBE_END)
    remote_header_path = _extract_marker_block(
        result.stdout, REMOTE_HEADER_PATH_START, REMOTE_HEADER_PATH_END
    )
    header_b64 = _extract_marker_block(result.stdout, REMOTE_HEADER_B64_START, REMOTE_HEADER_B64_END)
    if result.exit_code != 0 and not header_b64:
        raise RuntimeError(
            "remote riscv_vector.h export failed "
            f"(exit_code={result.exit_code}): stderr={result.stderr.strip() or '<empty>'}"
        )
    if not remote_header_path:
        raise RuntimeError(
            "remote riscv_vector.h export did not resolve a header path. "
            f"gcc_probe_excerpt={probe_output[:300]!r}"
        )
    if not header_b64:
        raise RuntimeError(
            "remote riscv_vector.h export resolved a header path but returned empty content. "
            f"remote_header_path={remote_header_path}"
        )
    try:
        header_text = base64.b64decode(header_b64).decode("utf-8")
    except Exception as exc:  # pragma: no cover - defensive path
        raise RuntimeError(
            f"unable to decode remote riscv_vector.h payload from {remote_header_path}"
        ) from exc
    return {
        "remote_header_path": remote_header_path,
        "header_text": header_text,
        "gcc_probe_output": probe_output,
        "duration_s": result.duration_s,
        "stderr": result.stderr,
        "exit_code": result.exit_code,
    }


def _normalize_prototype_chunk(chunk: str) -> str:
    return " ".join(chunk.replace("\n", " ").replace("\t", " ").split())


def _infer_profiles_for_prototype(name: str, prototype: str) -> list[str]:
    profiles: set[str] = set()
    lowered = prototype.lower()
    is_fp = "_f32" in name or "float" in lowered or "double" in lowered
    if any(token in name for token in ("vlse", "vsse", "_b", "vms", "vmerge")):
        profiles.add("stride_or_mixed_mutation")
    if is_fp:
        profiles.update({"vec1d_fp", "mat2d_fp"})
    else:
        profiles.update({"vec1d_int", "mat2d_int"})
    if "stride" in lowered:
        profiles.add("stride_or_mixed_mutation")
    return sorted(profiles)


def _parse_rvv_header_text(header_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    prototypes: list[dict[str, Any]] = []
    vector_types = sorted(set(VECTOR_TYPE_RE.findall(header_text)))
    for chunk in header_text.split(";"):
        normalized = _normalize_prototype_chunk(chunk)
        if "__riscv_" not in normalized or "(" not in normalized:
            continue
        match = HEADER_PROTOTYPE_RE.match(normalized)
        if match is None:
            continue
        prototype = f"{normalized};"
        prototypes.append(
            _prototype_entry(
                prototype=prototype,
                profiles=_infer_profiles_for_prototype(match.group("name"), prototype),
                category="header_extract",
            )
        )
    return prototypes, vector_types


def _uses_riscv_intrinsic_pragma(header_text: str) -> bool:
    normalized = " ".join(header_text.split())
    return '#pragma riscv intrinsic "vector"' in normalized


def dump_rvv_api_kb(
    config: ProjectConfig,
    *,
    output_path: Path | None = None,
    header_paths: list[Path] | None = None,
    remote: bool = False,
    runner: RemoteRunner | None = None,
) -> dict[str, Any]:
    if remote and header_paths:
        raise ValueError("dump-rvv-api-kb does not support --remote together with --header-path")
    entries: list[dict[str, Any]] = []
    vector_types: set[str] = set()
    sources: list[str] = []
    current_path: Path | None = None
    target_path: Path
    source = "builtin_fallback"
    run_id = _default_remote_kb_run_id()

    if remote:
        fetch_result = _fetch_remote_rvv_header(
            config,
            runner=runner or create_remote_runner(config),
            run_id=run_id,
        )
        header_snapshot_path = _default_remote_header_snapshot_path(config, run_id)
        header_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        header_snapshot_path.write_text(fetch_result["header_text"], encoding="utf-8")
        write_json_atomic(
            header_snapshot_path.with_suffix(".meta.json"),
            {
                "run_id": run_id,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "remote_header_path": fetch_result["remote_header_path"],
                "gcc_probe_output": fetch_result["gcc_probe_output"],
                "duration_s": fetch_result["duration_s"],
                "stderr": fetch_result["stderr"],
                "exit_code": fetch_result["exit_code"],
            },
        )
        parsed_entries, parsed_types = _parse_rvv_header_text(fetch_result["header_text"])
        if parsed_entries:
            entries.extend(parsed_entries)
            vector_types.update(parsed_types)
            source = "remote_header_extract"
        elif _uses_riscv_intrinsic_pragma(fetch_result["header_text"]):
            builtin = builtin_rvv_api_kb()
            entries.extend(list(builtin["intrinsics"]))
            vector_types.update(parsed_types)
            vector_types.update(builtin["vector_types"])
            source = "remote_header_pragma_bridge"
        else:
            raise RuntimeError(
                "remote riscv_vector.h export completed but no __riscv_* prototypes were parsed"
            )
        sources.append(fetch_result["remote_header_path"])
        target_path = output_path or _default_remote_kb_output_path(config, run_id)
        if output_path is None:
            current_path = config.grounding.rvv_kb_path

    for header_path in header_paths or []:
        header_text = header_path.read_text(encoding="utf-8")
        parsed_entries, parsed_types = _parse_rvv_header_text(header_text)
        entries.extend(parsed_entries)
        vector_types.update(parsed_types)
        sources.append(str(header_path))

    if not entries and not remote:
        builtin = builtin_rvv_api_kb()
        entries = list(builtin["intrinsics"])
        vector_types.update(builtin["vector_types"])
        source = "builtin_fallback"
        target_path = output_path or config.grounding.rvv_kb_path
    elif not remote:
        source = "header_extract"
        target_path = output_path or config.grounding.rvv_kb_path

    kb = {
        "version": "rvv_api_kb_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "sources": sources,
        "intrinsics": sorted(entries, key=lambda item: str(item["name"])),
        "vector_types": sorted(vector_types),
        "examples": _builtin_examples(),
    }
    write_json_atomic(target_path, kb)
    if current_path is not None and current_path != target_path:
        write_json_atomic(current_path, kb)
    return {
        "output_path": str(target_path),
        "current_path": str(current_path) if current_path else None,
        "intrinsic_count": len(kb["intrinsics"]),
        "vector_type_count": len(kb["vector_types"]),
        "source": source,
        "sources": sources,
    }


def load_rvv_api_kb(config: ProjectConfig) -> dict[str, Any]:
    if config.grounding.rvv_kb_path.exists():
        payload = read_json(config.grounding.rvv_kb_path)
        if isinstance(payload, dict) and payload.get("intrinsics"):
            return payload
    return builtin_rvv_api_kb()


def extract_rvv_symbols(code: str) -> list[str]:
    return sorted(set(RVV_SYMBOL_RE.findall(code)))


def _extract_function_spans(code: str) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for match in FUNCTION_RE.finditer(code):
        if not is_probable_function_match(match):
            continue
        brace_depth = 0
        started = False
        for index in range(match.end() - 1, len(code)):
            char = code[index]
            if char == "{":
                brace_depth += 1
                started = True
            elif char == "}":
                brace_depth -= 1
                if started and brace_depth == 0:
                    spans.append(
                        {
                            "name": match.group("name"),
                            "start": match.start(),
                            "end": index + 1,
                            "text": code[match.start() : index + 1].strip(),
                        }
                    )
                    break
        else:
            spans.append(
                {
                    "name": match.group("name"),
                    "start": match.start(),
                    "end": len(code),
                    "text": code[match.start() :].strip(),
                }
            )
    return spans


def _strip_leading_function_qualifiers(function_text: str) -> tuple[str, list[str]]:
    actions: list[str] = []
    updated = function_text
    while True:
        stripped = QUALIFIER_PREFIX_RE.sub("", updated, count=1)
        if stripped == updated:
            break
        updated = stripped
        actions.append("strip_function_qualifier_prefix")
    return updated, actions


def _normalized_type(value: str) -> str:
    return " ".join(value.split())


def _signature_matches_except_name(expected_code: str, candidate_code: str) -> bool:
    expected = parse_function_signature(expected_code)
    candidate = parse_function_signature(candidate_code)
    if expected is None or candidate is None:
        return False
    if _normalized_type(expected.return_type) != _normalized_type(candidate.return_type):
        return False
    if len(expected.arguments) != len(candidate.arguments):
        return False
    for expected_arg, candidate_arg in zip(expected.arguments, candidate.arguments, strict=True):
        if _normalized_type(expected_arg.base_type) != _normalized_type(candidate_arg.base_type):
            return False
        if expected_arg.is_pointer != candidate_arg.is_pointer:
            return False
        if expected_arg.array_rank != candidate_arg.array_rank:
            return False
    return True


def _rename_function(function_text: str, expected_name: str) -> tuple[str, list[str]]:
    signature = parse_function_signature(function_text)
    if signature is None or signature.function_name == expected_name:
        return function_text, []
    updated = re.sub(
        rf"\b{re.escape(signature.function_name)}\s*\(",
        f"{expected_name}(",
        function_text,
        count=1,
    )
    return updated, ["rename_function_to_target"]


def _try_autofix_function(seed_code: str, function_text: str) -> tuple[str, list[str]]:
    expected_signature = parse_function_signature(seed_code)
    if expected_signature is None:
        return function_text, []
    actions: list[str] = []
    updated, qualifier_actions = _strip_leading_function_qualifiers(function_text)
    actions.extend(qualifier_actions)
    if _signature_matches_except_name(seed_code, updated):
        renamed, rename_actions = _rename_function(updated, expected_signature.function_name)
        updated = renamed
        actions.extend(rename_actions)
    return updated, actions


def select_seed_grounding(
    seed: SeedRecord,
    *,
    prompt_profile: str,
    kb: dict[str, Any],
    max_prototypes: int,
    max_examples: int,
    intrinsic_whitelist: list[str] | None = None,
) -> dict[str, Any]:
    whitelist = intrinsic_whitelist or list(prompt_profile_intrinsic_whitelist(seed, prompt_profile))
    entries = list(kb.get("intrinsics", []))
    by_name = {str(item.get("name")): item for item in entries}

    selected: list[dict[str, Any]] = []
    for symbol_name in whitelist:
        if symbol_name in by_name:
            selected.append(by_name[symbol_name])
    if len(selected) < max_prototypes:
        for item in entries:
            profiles = set(item.get("profiles", []))
            if prompt_profile in profiles and item not in selected:
                selected.append(item)
            if len(selected) >= max_prototypes:
                break

    examples = [
        item
        for item in list(kb.get("examples", []))
        if item.get("profile") == prompt_profile
    ][:max_examples]
    return {
        "prompt_profile": prompt_profile,
        "prototype_entries": selected[:max_prototypes],
        "example_entries": examples,
        "kb_source": kb.get("source", "unknown"),
        "kb_version": kb.get("version", "unknown"),
        "seed_sample_id": seed.sample_id,
    }


def render_grounding_block(grounding_payload: dict[str, Any] | None) -> str:
    if not grounding_payload:
        return ""
    prototypes = list(grounding_payload.get("prototype_entries", []))
    examples = list(grounding_payload.get("example_entries", []))
    if not prototypes and not examples:
        return ""

    lines = [
        "Verified RVV API grounding:",
        f"- Knowledge base source: {grounding_payload.get('kb_source', 'unknown')}",
        f"- Knowledge base version: {grounding_payload.get('kb_version', 'unknown')}",
        "- Only use the verified symbols and prototype shapes listed below.",
    ]
    if prototypes:
        lines.append("Verified prototypes:")
        for entry in prototypes:
            lines.append(f"- {entry['prototype']}")
    if examples:
        lines.append("Canonical RVV examples:")
        for example in examples:
            lines.append(
                f"- [{example['id']}] {example['title']} | source={example['source']} | url={example['source_url']}"
            )
            lines.append(example["rvv_code"].rstrip())
    return "\n".join(lines) + "\n"


def postprocess_candidate_output(
    seed: SeedRecord,
    candidate_text: str,
    *,
    kb: dict[str, Any],
    enable_symbol_validation: bool,
    enable_ast_autofix: bool,
) -> tuple[str, dict[str, Any]]:
    stripped = candidate_text.strip()
    fenced_content, had_markdown_fence = strip_markdown_fences(stripped)
    expected_signature = parse_function_signature(seed.seed_code)
    expected_name = expected_signature.function_name if expected_signature else ""
    function_spans = _extract_function_spans(fenced_content)

    selected_function = ""
    extracted_by_name = False
    if expected_name:
        for item in function_spans:
            if item["name"] == expected_name:
                selected_function = str(item["text"])
                extracted_by_name = True
                break
    if not selected_function and function_spans:
        selected_function = str(function_spans[0]["text"])
    if not selected_function:
        selected_function = extract_first_function(fenced_content) or fenced_content.strip()

    autofix_actions: list[str] = []
    if enable_ast_autofix and selected_function:
        selected_function, autofix_actions = _try_autofix_function(seed.seed_code, selected_function)

    rvv_symbols = extract_rvv_symbols(selected_function)
    unknown_symbols = [
        symbol
        for symbol in rvv_symbols
        if symbol not in {str(item.get("name")) for item in list(kb.get("intrinsics", []))}
    ]
    return selected_function, {
        "had_markdown_fence": had_markdown_fence,
        "raw_length_chars": len(stripped),
        "generated_length_chars": len(selected_function),
        "function_extracted": bool(function_spans),
        "target_function_found": extracted_by_name,
        "autofix_actions": autofix_actions,
        "rvv_symbols": rvv_symbols,
        "unknown_rvv_symbols": unknown_symbols,
        "riscv_vector_header_present": "<riscv_vector.h>" in fenced_content,
        "rvv_intrinsic_present": bool(rvv_symbols),
    }


def mine_rvv_repair_traces(
    config: ProjectConfig,
    *,
    candidate_manifest: Path | None = None,
    backbone_dataset_dir: Path | None = None,
    teacher_run_id: str | None = None,
    output_path: Path | None = None,
    limit: int | None = None,
    high_value_compile_fail_only: bool = False,
) -> dict[str, Any]:
    source_path = candidate_manifest or config.paths.candidate_manifest
    records = [CandidateRecord.from_dict(item) for item in read_jsonl(source_path)]
    requested_sample_ids = {record.sample_id for record in records}
    teacher_source = (
        f"backbone_dataset:{backbone_dataset_dir}"
        if backbone_dataset_dir is not None
        else f"teacher_run:{teacher_run_id}"
    )
    if backbone_dataset_dir is None and not teacher_run_id:
        teacher_records = _fallback_repair_teacher_records_from_candidates(
            records,
            sample_ids=requested_sample_ids,
        )
        teacher_source = "candidate_positive_fallback"
    else:
        teacher_records = _load_repair_teacher_records(
            config,
            backbone_dataset_dir=backbone_dataset_dir,
            teacher_run_id=teacher_run_id,
            sample_ids=requested_sample_ids,
        )
    traces, trace_summary = build_repair_traces(
        candidate_records=records,
        teacher_records=teacher_records,
        limit=limit,
        high_value_compile_fail_only=high_value_compile_fail_only,
    )

    target_path = output_path or _artifact_output_path(
        config.root_dir, ALIGNMENT_ROOT_DIR, "repair_traces.jsonl"
    )
    write_jsonl_atomic(target_path, traces)
    summary_path = target_path.with_suffix(".summary.json")
    summary = {
        "output_path": str(target_path),
        "trace_count": len(traces),
        "source_manifest": str(source_path),
        "teacher_source": teacher_source,
        **trace_summary,
    }
    write_json_atomic(summary_path, summary)
    return summary


def _teacher_prompt_profile_from_metadata(metadata: dict[str, Any]) -> str:
    prompt_profile = str(metadata.get("prompt_profile", "") or "").strip()
    if prompt_profile:
        return prompt_profile
    if bool(metadata.get("is_strided", False)):
        return "stride_or_mixed_mutation"
    profile_bucket = str(metadata.get("profile_bucket", "vec1d_int") or "").strip()
    return profile_bucket or "vec1d_int"


def _load_backbone_teacher_train_records(
    backbone_dataset_dir: Path,
    *,
    sample_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    records_by_sample_id: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(backbone_dataset_dir / "dataset.train.jsonl"):
        if str(record.get("source", "")) != "teacher_rewrite":
            continue
        metadata = dict(record.get("metadata", {}))
        sample_id = str(metadata.get("sample_id", "")).strip()
        if not sample_id:
            continue
        if sample_ids is not None and sample_id not in sample_ids:
            continue
        records_by_sample_id[sample_id] = record
    return records_by_sample_id


def _load_repair_teacher_records(
    config: ProjectConfig,
    *,
    backbone_dataset_dir: Path | None,
    teacher_run_id: str | None,
    sample_ids: set[str] | None,
) -> dict[str, dict[str, Any]]:
    if backbone_dataset_dir is not None:
        return _load_backbone_teacher_train_records(
            backbone_dataset_dir,
            sample_ids=sample_ids,
        )
    if not teacher_run_id:
        raise ValueError(
            "mine-rvv-repair-traces requires --backbone-dataset-dir or --teacher-run-id"
        )
    from rvv_sft.teacher_rewrites import (
        load_teacher_rewrite_records,
        promote_teacher_record_tier,
        teacher_record_priority,
    )

    selected_by_sample_id: dict[str, Any] = {}
    for record in load_teacher_rewrite_records(config, teacher_run_id):
        if record.split != "train":
            continue
        if record.static_gate_status != "accepted":
            continue
        if promote_teacher_record_tier(record) == "pending":
            continue
        if sample_ids is not None and record.sample_id not in sample_ids:
            continue
        current = selected_by_sample_id.get(record.sample_id)
        if current is None or teacher_record_priority(record) < teacher_record_priority(current):
            selected_by_sample_id[record.sample_id] = record
    return {
        sample_id: {
            "id": f"teacher::{record.sample_id}::{record.recipe_id}",
            "source": "teacher_rewrite",
            "response": record.response,
            "metadata": {
                "sample_id": record.sample_id,
                "seed_code": record.seed_code,
                "profile_bucket": record.profile_bucket,
                "is_strided": record.is_strided,
                "prompt_profile": str(record.metadata.get("prompt_profile", "") or ""),
            },
        }
        for sample_id, record in selected_by_sample_id.items()
    }


def _fallback_repair_teacher_records_from_candidates(
    candidate_records: list[CandidateRecord],
    *,
    sample_ids: set[str] | None,
) -> dict[str, dict[str, Any]]:
    records_by_sample_id: dict[str, dict[str, Any]] = {}
    for record in candidate_records:
        if sample_ids is not None and record.sample_id not in sample_ids:
            continue
        prompt_profile = ""
        positive_candidate = None
        for candidate in record.sorted_candidate_pool():
            candidate_profile = str(candidate.metadata.get("prompt_profile", "") or "").strip()
            if candidate_profile and not prompt_profile:
                prompt_profile = candidate_profile
            if candidate.status != "ok":
                continue
            if not str(candidate.content or "").strip():
                continue
            if _repair_failure_metadata(candidate) is not None:
                continue
            if (
                candidate.generation_stage == READY_FOR_VERIFICATION_STAGE
                or candidate.metadata.get("compile_feedback_passed", False)
                or (
                    candidate.verification is not None
                    and candidate.verification.compile_pass is True
                    and candidate.verification.test_pass is not False
                )
            ):
                positive_candidate = candidate
                break
        if positive_candidate is None:
            continue
        is_strided = prompt_profile == "stride_or_mixed_mutation"
        records_by_sample_id[record.sample_id] = {
            "id": f"candidate_positive::{record.sample_id}",
            "source": "candidate_positive_fallback",
            "response": positive_candidate.content,
            "metadata": {
                "sample_id": record.sample_id,
                "seed_code": record.seed_code,
                "profile_bucket": prompt_profile if prompt_profile and not is_strided else "vec1d_int",
                "is_strided": is_strided,
                "prompt_profile": prompt_profile,
            },
        }
    return records_by_sample_id


def _repair_failure_priority(stage: str, reason: str) -> int:
    if stage == "semantic_bug":
        return REPAIR_FAILURE_PRIORITY["semantic_bug"]
    if reason in REPAIR_FAILURE_PRIORITY:
        return REPAIR_FAILURE_PRIORITY[reason]
    if stage in REPAIR_FAILURE_PRIORITY:
        return REPAIR_FAILURE_PRIORITY[stage]
    return len(REPAIR_FAILURE_PRIORITY)


def _is_high_value_compile_failure(reason: str) -> bool:
    return reason in {
        "hallucinated_intrinsic",
        "masked_signature_error",
        "type_or_lmul_mismatch",
        "missing_header_or_typedef",
        "no __riscv_* intrinsic detected",
    }


def _repair_failure_metadata(candidate: Any) -> tuple[str, str, str, tuple[int, int, int]] | None:
    if bool(getattr(candidate, "metadata", {}).get("template_rewrite_used", False)):
        return None
    verification = getattr(candidate, "verification", None)
    if verification is not None:
        if verification.compile_pass is False:
            reason = str(
                verification.metadata.get("compile_failure_reason", "")
                or verification.classification
                or getattr(candidate, "failure_reason", "")
                or getattr(candidate, "generation_stage", "")
            ).strip() or "compile_fail"
            diagnostics = str(
                verification.stdout
                or verification.stderr
                or verification.metadata.get("compile_failure_reason", "")
                or verification.classification
                or getattr(candidate, "error", "")
                or getattr(candidate, "failure_reason", "")
            ).strip() or "compile failed"
            return (
                "compile_fail",
                reason,
                diagnostics,
                (
                    _repair_failure_priority("compile_fail", reason),
                    getattr(candidate, "pool_index", 0) if getattr(candidate, "pool_index", None) is not None else 0,
                    len(getattr(candidate, "content", "") or ""),
                ),
            )
        if verification.compile_pass and verification.test_pass is False:
            diagnostics = str(
                verification.stdout
                or verification.stderr
                or verification.classification
                or getattr(candidate, "error", "")
                or getattr(candidate, "failure_reason", "")
            ).strip() or "semantic validation failed"
            return (
                "semantic_bug",
                "semantic_bug",
                diagnostics,
                (
                    _repair_failure_priority("semantic_bug", "semantic_bug"),
                    getattr(candidate, "pool_index", 0) if getattr(candidate, "pool_index", None) is not None else 0,
                    len(getattr(candidate, "content", "") or ""),
                ),
            )

    if (
        getattr(candidate, "status", "") == "ok"
        and getattr(candidate, "generation_stage", "") == READY_FOR_VERIFICATION_STAGE
    ):
        return None

    stage = str(getattr(candidate, "generation_stage", "") or "compile_fail").strip() or "compile_fail"
    reason = str(
        getattr(candidate, "failure_reason", "")
        or getattr(candidate, "error", "")
        or stage
    ).strip() or stage
    diagnostics = str(
        getattr(candidate, "metadata", {}).get("compile_feedback_last_error_excerpt", "")
        or getattr(candidate, "error", "")
        or getattr(candidate, "failure_reason", "")
        or stage
    ).strip() or "generation failed"
    return (
        stage,
        reason,
        diagnostics,
        (
            _repair_failure_priority(stage, reason),
            getattr(candidate, "pool_index", 0) if getattr(candidate, "pool_index", None) is not None else 0,
            len(getattr(candidate, "content", "") or ""),
        ),
    )


def _select_repair_entries(
    entries: list[dict[str, Any]],
    *,
    limit: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible_sample_ids = {str(entry.get("sample_id", "")) for entry in entries if str(entry.get("sample_id", ""))}
    target = len(eligible_sample_ids)
    if limit is not None:
        target = min(target, max(0, int(limit)))

    grouped: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
    for entry in sorted(entries, key=lambda item: tuple(item.get("priority", ()))):
        grouped[
            (
                str(entry.get("prompt_profile", "")),
                str(entry.get("failure_reason", "")),
            )
        ].append(entry)

    stratum_order = sorted(
        grouped,
        key=lambda item: (
            len(grouped[item]),
            tuple(grouped[item][0].get("priority", ())) if grouped[item] else (),
            item,
        ),
    )
    used_sample_ids: set[str] = set()
    selected: list[dict[str, Any]] = []
    while len(selected) < target:
        progressed = False
        for stratum in stratum_order:
            queue = grouped[stratum]
            while queue and str(queue[0].get("sample_id", "")) in used_sample_ids:
                queue.popleft()
            if not queue:
                continue
            entry = queue.popleft()
            sample_id = str(entry.get("sample_id", ""))
            if sample_id:
                used_sample_ids.add(sample_id)
            selected.append(entry)
            progressed = True
            if len(selected) >= target:
                break
        if not progressed:
            break

    summary = {
        "eligible_sample_count": len(eligible_sample_ids),
        "pool_trace_count": len(entries),
        "failure_reason_counts": dict(Counter(str(entry.get("failure_reason", "")) for entry in selected)),
        "failure_stage_counts": dict(Counter(str(entry.get("failure_stage", "")) for entry in selected)),
        "prompt_profile_counts": dict(Counter(str(entry.get("prompt_profile", "")) for entry in selected)),
    }
    return selected, summary


def build_repair_traces(
    *,
    candidate_records: list[CandidateRecord],
    teacher_records: dict[str, dict[str, Any]],
    limit: int | None = None,
    high_value_compile_fail_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    skipped_without_teacher = 0
    skipped_without_failure = 0
    filtered_low_value_compile_fail_count = 0
    for record in candidate_records:
        teacher_record = teacher_records.get(record.sample_id)
        if teacher_record is None:
            skipped_without_teacher += 1
            continue
        teacher_metadata = dict(teacher_record.get("metadata", {}))
        teacher_prompt_profile = _teacher_prompt_profile_from_metadata(teacher_metadata)
        sample_entry_count = 0
        for candidate in record.sorted_candidate_pool():
            failure = _repair_failure_metadata(candidate)
            if failure is None:
                continue
            failure_stage, failure_reason, diagnostics, priority = failure
            if high_value_compile_fail_only and failure_stage == "compile_fail":
                if not _is_high_value_compile_failure(failure_reason):
                    filtered_low_value_compile_fail_count += 1
                    continue
            entries.append(
                {
                    "sample_id": record.sample_id,
                    "prompt_profile": teacher_prompt_profile,
                    "teacher_profile_bucket": str(teacher_metadata.get("profile_bucket", "")),
                    "teacher_is_strided": bool(teacher_metadata.get("is_strided", False)),
                    "failure_stage": failure_stage,
                    "failure_reason": failure_reason,
                    "diagnostics": diagnostics,
                    "broken_candidate": candidate.content,
                    "repaired_candidate": str(teacher_record.get("response", "")),
                    "seed_code": str(teacher_metadata.get("seed_code", record.seed_code)),
                    "prompt": record.prompt,
                    "provider": candidate.provider,
                    "model": candidate.model,
                    "teacher_response_source": str(teacher_record.get("source", "")),
                    "priority": priority,
                }
            )
            sample_entry_count += 1
        if sample_entry_count == 0:
            skipped_without_failure += 1

    selected_entries, selection_summary = _select_repair_entries(entries, limit=limit)
    traces = [
        {
            "sample_id": entry["sample_id"],
            "prompt_profile": entry["prompt_profile"],
            "teacher_profile_bucket": entry["teacher_profile_bucket"],
            "teacher_is_strided": entry["teacher_is_strided"],
            "failure_stage": entry["failure_stage"],
            "failure_reason": entry["failure_reason"],
            "diagnostics": entry["diagnostics"],
            "broken_candidate": entry["broken_candidate"],
            "repaired_candidate": entry["repaired_candidate"],
            "seed_code": entry["seed_code"],
            "prompt": entry["prompt"],
            "provider": entry["provider"],
            "model": entry["model"],
            "teacher_response_source": entry["teacher_response_source"],
        }
        for entry in selected_entries
    ]
    summary = {
        **selection_summary,
        "teacher_record_count": len(teacher_records),
        "skipped_without_teacher_count": skipped_without_teacher,
        "skipped_without_failure_count": skipped_without_failure,
        "high_value_compile_fail_only": high_value_compile_fail_only,
        "filtered_low_value_compile_fail_count": filtered_low_value_compile_fail_count,
    }
    return traces, summary


def _invalid_symbol_variant(symbol_name: str) -> str:
    if symbol_name.endswith("_i32m1"):
        return symbol_name.replace("_i32m1", "_i32mx")
    if symbol_name.endswith("_f32m1"):
        return symbol_name.replace("_f32m1", "_f32mx")
    return f"{symbol_name}_bad"


def build_rvv_alignment_corpus(
    config: ProjectConfig,
    *,
    run_id: str | None = None,
    candidate_manifest: Path | None = None,
    backbone_dataset_dir: Path | None = None,
    teacher_run_id: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    active_run_id = run_id or datetime.now(timezone.utc).strftime("rvv_alignment_%Y%m%dT%H%M%SZ")
    output_dir = config.paths.artifact_dir / ALIGNMENT_ROOT_DIR / active_run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    kb = load_rvv_api_kb(config)
    repair_summary = mine_rvv_repair_traces(
        config,
        candidate_manifest=candidate_manifest,
        backbone_dataset_dir=backbone_dataset_dir,
        teacher_run_id=teacher_run_id,
        output_path=output_dir / "repair_tasks.jsonl",
        limit=limit,
    )
    repair_tasks = read_jsonl(output_dir / "repair_tasks.jsonl")

    api_tasks: list[dict[str, Any]] = []
    for entry in list(kb.get("intrinsics", [])):
        api_tasks.append(
            {
                "task_type": "api_prototype",
                "symbol": entry["name"],
                "prompt": (
                    f"Emit the exact GCC 14 style C prototype for the RVV intrinsic `{entry['name']}`. "
                    "Return only one C prototype."
                ),
                "response": entry["prototype"],
                "metadata": {
                    "profiles": list(entry.get("profiles", [])),
                    "category": entry.get("category", ""),
                },
            }
        )
        api_tasks.append(
            {
                "task_type": "api_symbol_validation",
                "symbol": entry["name"],
                "prompt": (
                    "For the following candidate RVV symbol, answer with exactly `valid` or `invalid` "
                    f"for GCC 14 style <riscv_vector.h>: {entry['name']}"
                ),
                "response": "valid",
                "metadata": {
                    "valid_reference_symbol": entry["name"],
                    "candidate_symbol": entry["name"],
                },
            }
        )
        invalid_symbol = _invalid_symbol_variant(str(entry["name"]))
        api_tasks.append(
            {
                "task_type": "api_symbol_validation",
                "symbol": entry["name"],
                "prompt": (
                    "For the following candidate RVV symbol, answer with exactly `valid` or `invalid` "
                    f"for GCC 14 style <riscv_vector.h>: {invalid_symbol}"
                ),
                "response": "invalid",
                "metadata": {
                    "valid_reference_symbol": entry["name"],
                    "invalid_symbol": invalid_symbol,
                },
            }
        )

    canonical_tasks = [
        {
            "task_type": "canonical_rewrite",
            "example_id": example["id"],
            "prompt": (
                "Rewrite the scalar C function using only the verified RVV API slice. "
                "Return function-level code only.\n\n"
                f"Scalar function:\n{example['scalar_code']}"
            ),
            "response": example["rvv_code"],
            "metadata": {
                "profile": example["profile"],
                "source": example["source"],
                "source_url": example["source_url"],
            },
        }
        for example in list(kb.get("examples", []))
    ]

    corpus: list[dict[str, Any]] = []
    for index, task in enumerate(api_tasks):
        corpus.append({"id": f"api_{index:05d}", **task})
    for index, task in enumerate(canonical_tasks):
        corpus.append({"id": f"canonical_{index:05d}", **task})
    for index, task in enumerate(repair_tasks):
        corpus.append(
            {
                "id": f"repair_{index:05d}",
                "task_type": "repair",
                "prompt": (
                    "The following RVV rewrite failed. Rewrite it from scratch so it uses valid GCC 14 "
                    "<riscv_vector.h> intrinsics and preserves the scalar signature and semantics.\n\n"
                    f"Scalar function:\n{task['seed_code']}\n\n"
                    f"Broken candidate:\n{task['broken_candidate']}\n\n"
                    f"Diagnostics:\n{task['diagnostics']}\n"
                ),
                "response": task["repaired_candidate"],
                "metadata": {
                    "sample_id": task["sample_id"],
                    "failure_stage": task["failure_stage"],
                    "failure_reason": task["failure_reason"],
                    "prompt_profile": task["prompt_profile"],
                },
            }
        )

    write_jsonl_atomic(output_dir / "api_tasks.jsonl", api_tasks)
    write_jsonl_atomic(output_dir / "canonical_tasks.jsonl", canonical_tasks)
    write_jsonl_atomic(output_dir / "corpus.jsonl", corpus)
    summary = {
        "run_id": active_run_id,
        "output_dir": str(output_dir),
        "api_task_count": len(api_tasks),
        "canonical_task_count": len(canonical_tasks),
        "repair_task_count": len(repair_tasks),
        "total_task_count": len(corpus),
        "repair_trace_summary": repair_summary,
        "kb_source": kb.get("source", "unknown"),
        "kb_version": kb.get("version", "unknown"),
    }
    write_json_atomic(output_dir / "summary.json", summary)
    return summary


def eval_rvv_alignment(
    config: ProjectConfig,
    *,
    candidate_manifest: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    source_path = candidate_manifest or config.paths.candidate_manifest
    records = [CandidateRecord.from_dict(item) for item in read_jsonl(source_path)]
    candidate_pool = [
        candidate
        for record in records
        for candidate in record.sorted_candidate_pool()
    ]
    candidate_count = len(candidate_pool)
    stage_counts = Counter(candidate.generation_stage or "pending" for candidate in candidate_pool)
    failure_reason_counts = Counter(candidate.failure_reason or candidate.generation_stage for candidate in candidate_pool)
    compile_pass_candidates = [
        candidate
        for candidate in candidate_pool
        if candidate.metadata.get("compile_feedback_passed", False)
        or (candidate.verification is not None and candidate.verification.compile_pass)
    ]
    per_sample_compile_pass = Counter(
        record.sample_id
        for record in records
        for candidate in record.sorted_candidate_pool()
        if candidate.metadata.get("compile_feedback_passed", False)
        or (candidate.verification is not None and candidate.verification.compile_pass)
    )
    samples_with_two_compile_pass = sum(1 for count in per_sample_compile_pass.values() if count >= 2)
    sample_count = len(records)
    compile_pass_rate = len(compile_pass_candidates) / candidate_count if candidate_count else 0.0
    hallucinated_intrinsic_rate = (
        failure_reason_counts.get("hallucinated_intrinsic", 0) / candidate_count
        if candidate_count
        else 0.0
    )
    signature_mismatch_rate = (
        stage_counts.get("signature_mismatch", 0) / candidate_count if candidate_count else 0.0
    )
    non_function_output_rate = (
        stage_counts.get("non_function_output", 0) / candidate_count if candidate_count else 0.0
    )
    samples_with_two_compile_pass_rate = (
        samples_with_two_compile_pass / sample_count if sample_count else 0.0
    )
    evaluation = {
        "source_manifest": str(source_path),
        "sample_count": sample_count,
        "candidate_count": candidate_count,
        "compile_pass_candidates": len(compile_pass_candidates),
        "compile_pass_rate": compile_pass_rate,
        "hallucinated_intrinsic_rate": hallucinated_intrinsic_rate,
        "signature_mismatch_rate": signature_mismatch_rate,
        "non_function_output_rate": non_function_output_rate,
        "samples_with_two_compile_pass": samples_with_two_compile_pass,
        "samples_with_two_compile_pass_rate": samples_with_two_compile_pass_rate,
        "stage_counts": dict(stage_counts),
        "failure_reason_counts": dict(failure_reason_counts),
        "thresholds": dict(DEFAULT_EVAL_LIMITS),
        "targets_met": {
            "compile_pass_rate": compile_pass_rate >= DEFAULT_EVAL_LIMITS["compile_pass_rate"],
            "hallucinated_intrinsic_rate": hallucinated_intrinsic_rate <= DEFAULT_EVAL_LIMITS["hallucinated_intrinsic_rate"],
            "signature_mismatch_rate": signature_mismatch_rate <= DEFAULT_EVAL_LIMITS["signature_mismatch_rate"],
            "non_function_output_rate": non_function_output_rate <= DEFAULT_EVAL_LIMITS["non_function_output_rate"],
            "samples_with_two_compile_pass_rate": (
                samples_with_two_compile_pass_rate
                >= DEFAULT_EVAL_LIMITS["samples_with_two_compile_pass_rate"]
            ),
        },
    }
    target_path = output_path or _artifact_output_path(config.root_dir, ALIGNMENT_ROOT_DIR, "eval.json")
    write_json_atomic(target_path, evaluation)
    return evaluation
