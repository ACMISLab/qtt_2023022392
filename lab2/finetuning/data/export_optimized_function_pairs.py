#!/usr/bin/env python3
"""Export scalar/RVV rewrite pairs from the Lab2 finetuning dataset."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


DATASET_DIR = Path("dataset/optimized_shared_success_plus_api_20260403T043843Z")
INPUT_JSONL = DATASET_DIR / "dataset.jsonl"
OUTPUT_DIR = Path("optimized_shared_success_plus_api_20260403T043843Z_function_pairs")


def clean_name(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return (cleaned or fallback)[:96]


def get_message(record: dict[str, Any], role: str) -> str:
    for message in record.get("messages", []):
        if message.get("role") == role:
            return str(message.get("content", ""))
    if role == "user":
        return str(record.get("prompt", ""))
    if role == "assistant":
        return str(record.get("response", ""))
    return ""


def extract_scalar(prompt: str) -> str:
    markers = ("### Scalar Function:\n", "Scalar function:\n")
    for marker in markers:
        if marker in prompt:
            return prompt.split(marker, 1)[1].strip()
    return ""


def write_text_lf(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_pair_file(
    path: Path,
    record: dict[str, Any],
    scalar_code: str,
    rvv_code: str,
    sequence: int,
) -> None:
    metadata = dict(record.get("metadata", {}))
    header_lines = [
        "/*",
        " * Lab2 finetuning scalar/RVV function pair.",
        f" * Sequence: {sequence:04d}",
        f" * Dataset record id: {record.get('id', '')}",
        f" * sample_id: {metadata.get('sample_id', '')}",
        f" * split: {record.get('split', '')}",
        f" * source: {record.get('source', '')}",
        f" * source_origin: {metadata.get('source_origin', '')}",
        f" * profile_bucket: {metadata.get('profile_bucket', '')}",
        " *",
        " * The scalar implementation is kept in a disabled block so this file",
        " * can still be opened or compiled with only the active RVV function visible.",
        " */",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdbool.h>",
        "#include <math.h>",
        "#include <riscv_vector.h>",
        "",
        "/* ===== Scalar function from the prompt ===== */",
        "#if 0",
        scalar_code.rstrip(),
        "#endif",
        "",
        "/* ===== RVV optimized function from the dataset response ===== */",
        rvv_code.rstrip(),
        "",
    ]
    write_text_lf(path, "\n".join(header_lines))


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    input_path = base_dir / INPUT_JSONL
    output_dir = base_dir / OUTPUT_DIR
    if not input_path.exists():
        raise FileNotFoundError(f"missing dataset: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    skipped_counts: Counter[str] = Counter()

    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            task_type = str(record.get("task_type", ""))
            counts[task_type] += 1
            if task_type != "rewrite":
                skipped_counts[task_type] += 1
                continue

            prompt = get_message(record, "user")
            rvv_code = get_message(record, "assistant").strip()
            scalar_code = extract_scalar(prompt)
            if not scalar_code:
                raise ValueError(f"could not extract scalar function at line {line_number}")
            if not rvv_code:
                raise ValueError(f"missing RVV response at line {line_number}")

            metadata = dict(record.get("metadata", {}))
            sample_id = str(metadata.get("sample_id", "") or record.get("id", ""))
            source = str(record.get("source", ""))
            split = str(record.get("split", ""))
            sequence = len(manifest_rows) + 1
            filename = (
                f"{sequence:04d}__"
                f"{clean_name(sample_id, 'sample')}__"
                f"{clean_name(source, 'source')}.c"
            )
            relative_path = Path(filename)
            write_pair_file(output_dir / relative_path, record, scalar_code, rvv_code, sequence)

            source_counts[source] += 1
            split_counts[split] += 1
            manifest_rows.append(
                {
                    "sequence": f"{sequence:04d}",
                    "file": relative_path.as_posix(),
                    "record_id": str(record.get("id", "")),
                    "sample_id": sample_id,
                    "split": split,
                    "source": source,
                    "source_origin": str(metadata.get("source_origin", "")),
                    "profile_bucket": str(metadata.get("profile_bucket", "")),
                    "optimized_dataset_index": str(metadata.get("optimized_dataset_index", "")),
                    "optimized_function_file": str(metadata.get("optimized_function_file", "")),
                }
            )

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    readme = f"""# optimized_shared_success_plus_api_20260403T043843Z 函数配对展示

本目录由 `../export_optimized_function_pairs.py` 从
`../dataset/optimized_shared_success_plus_api_20260403T043843Z/dataset.jsonl` 生成。

用途：按“一对函数一个 `.c` 文件”的形式展示训练数据中的标量函数和对应 RVV 优化函数，便于人工阅读、抽查和汇报材料引用。

导出规则：

- 仅导出 `task_type == "rewrite"` 的函数改写样本。
- 每个 `.c` 文件包含数据来源注释、原始标量函数和 RVV 优化函数。
- 标量函数放在 `#if 0 ... #endif` 中，保持原签名和原文，避免与 RVV 函数同名导致重复定义。
- RVV 优化函数为数据集 `response` 中的函数级代码。
- `manifest.csv` 记录文件名、record id、sample_id、split、source、source_origin 等回溯字段。

统计：

- 输入记录总数：{sum(counts.values())}
- 导出的 rewrite 函数对：{len(manifest_rows)}
- 跳过的 API 符号/原型辅助样本：{sum(skipped_counts.values())}
- split 分布：{dict(sorted(split_counts.items()))}
- source 分布：{dict(sorted(source_counts.items()))}
"""
    write_text_lf(output_dir / "README.md", readme)

    summary = {
        "input_jsonl": str(INPUT_JSONL).replace("\\", "/"),
        "output_dir": str(OUTPUT_DIR).replace("\\", "/"),
        "input_record_count": sum(counts.values()),
        "exported_pair_count": len(manifest_rows),
        "task_type_counts": dict(sorted(counts.items())),
        "skipped_task_type_counts": dict(sorted(skipped_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
    }
    write_text_lf(output_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
