from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable


COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
FENCED_BLOCK_RE = re.compile(r"```(?:[A-Za-z0-9_+-]+)?\s*(.*?)```", re.DOTALL)
TOKEN_RE = re.compile(
    r"[A-Za-z_]\w*|0x[0-9A-Fa-f]+|\d+\.\d+|\d+|==|!=|<=|>=|&&|\|\||->|[{}()\[\];,.*+\-/%<>!=&|^~?:]"
)
C_KEYWORDS = {
    "__fp16",
    "_Float16",
    "auto",
    "break",
    "case",
    "char",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extern",
    "float",
    "for",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "register",
    "restrict",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "switch",
    "typedef",
    "union",
    "unsigned",
    "void",
    "volatile",
    "while",
}
FUNCTION_RE = re.compile(
    r"(?:[A-Za-z_]\w*[\s\*]+)+(?P<name>[A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{",
    re.MULTILINE,
)
CONTROL_FLOW_NAMES = {"if", "for", "while", "switch", "else", "do", "case", "default"}


def is_probable_function_match(match: re.Match[str] | None) -> bool:
    if match is None:
        return False
    name = match.groupdict().get("name", "")
    if not name or name in C_KEYWORDS or name in CONTROL_FLOW_NAMES:
        return False
    prefix = match.string[max(0, match.start() - 32) : match.start()]
    return re.search(r"(?:^|[\s{};])(?:else|case|default)\s*$", prefix) is None


def ensure_within_root(root: Path, candidate: Path) -> Path:
    root = root.resolve()
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path escapes workspace root: {candidate}") from exc
    return candidate


def resolve_workspace_path(root: Path, value: str | Path) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    return ensure_within_root(root, candidate)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, payload: Any) -> None:
    ensure_parent(path)
    with tempfile.NamedTemporaryFile(
        "w",
        dir=path.parent,
        encoding="utf-8",
        delete=False,
        prefix=f".{path.name}.",
        suffix=".tmp",
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        tmp_path = Path(handle.name)
    tmp_path.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(json.loads(stripped))
    return records


def read_sample_manifest_overrides(path: Path) -> dict[str, dict[str, Any]]:
    overrides: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return overrides
    for item in read_jsonl(path):
        merged: dict[str, Any] = {}
        metadata = item.get("metadata", {})
        if isinstance(metadata, dict):
            merged.update(metadata)
        for key, value in item.items():
            if key == "metadata":
                continue
            merged[key] = value
        sample_id = str(merged.get("sample_id", "")).strip()
        if sample_id:
            merged["sample_id"] = sample_id
            overrides[sample_id] = merged
    return overrides


def read_sample_id_manifest(path: Path) -> set[str]:
    return set(read_sample_manifest_overrides(path))


def write_jsonl_atomic(path: Path, records: Iterable[dict[str, Any]]) -> None:
    ensure_parent(path)
    with tempfile.NamedTemporaryFile(
        "w",
        dir=path.parent,
        encoding="utf-8",
        delete=False,
        prefix=f".{path.name}.",
        suffix=".tmp",
    ) as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
        tmp_path = Path(handle.name)
    tmp_path.replace(path)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def strip_comments(code: str) -> str:
    return COMMENT_RE.sub("", code)


def normalize_code(code: str) -> str:
    stripped = strip_comments(code)
    return " ".join(stripped.split())


def structural_fingerprint(code: str) -> str:
    stripped = strip_comments(code)
    tokens = []
    for token in TOKEN_RE.findall(stripped):
        if token[0].isalpha() or token[0] == "_":
            tokens.append(token if token in C_KEYWORDS else "ID")
        elif token[0].isdigit():
            tokens.append("NUM")
        else:
            tokens.append(token)
    return " ".join(tokens)


def extract_function_name(code: str, default: str = "unknown_fn") -> str:
    for match in FUNCTION_RE.finditer(strip_comments(code)):
        if is_probable_function_match(match):
            return match.group("name")
    return default


def contains_rvv_intrinsics(code: str) -> bool:
    return "__riscv_" in code or bool(re.search(r"\bv(?:bool|int|uint|float)\d", code))


def contains_riscv_vector_header(code: str) -> bool:
    return "<riscv_vector.h>" in code or '#include "riscv_vector.h"' in code


def strip_markdown_fences(text: str) -> tuple[str, bool]:
    stripped = text.strip()
    if "```" not in stripped:
        return stripped, False
    match = FENCED_BLOCK_RE.search(stripped)
    if match is not None:
        return match.group(1).strip(), True
    lines = [line for line in stripped.splitlines() if not line.lstrip().startswith("```")]
    return "\n".join(lines).strip(), True


def extract_first_function(code: str) -> str:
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
                    return code[match.start() : index + 1].strip()
        return code[match.start() :].strip()
    return ""


def parse_benchmark_metrics(value: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key in ("reference_cycles", "candidate_cycles", "cycles", "ratio"):
        pattern = rf"{key}\s*=\s*([0-9]+(?:\.[0-9]+)?)"
        match = re.search(pattern, value)
        if match:
            metrics[key] = float(match.group(1))
    return metrics


def parse_cycles(value: str) -> int | None:
    metrics = parse_benchmark_metrics(value)
    if "candidate_cycles" in metrics:
        return int(metrics["candidate_cycles"])
    if "cycles" in metrics:
        return int(metrics["cycles"])
    match = re.search(r"(?:cycles\s*=\s*)?(\d+)", value)
    if not match:
        return None
    return int(match.group(1))
