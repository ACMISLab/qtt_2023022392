#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate Chapter 3 physical-machine SIFT results.

The runner scripts keep raw timing, perf report, and annotate files.  This
script turns those files into the table-oriented CSV artifacts used by
lab1/第三章内容.md.  It is intentionally tolerant of smoke runs that only
contain IVF_FLAT query data.
"""

from __future__ import annotations

import argparse
import ast
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


PERF_LINE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)%\s+(\S+)\s+(\S+)\s+\[(\.|k)\]\s+(.*)$")
ANNOTATE_LINE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*:\s+[0-9a-fA-F]+:\s+(.+?)\s*$")

BUILD_TABLE = "表3-3_索引构建热点.csv"
ANNOTATE_TABLE = "表3-4_vector_l2_squared_distance指令热点.csv"
QUERY_TABLE = "表3-5_索引查询热点与QPS.csv"
MANIFEST_TABLE = "第三章物理机结果_manifest.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate Chapter 3 physical SIFT result artifacts.")
    parser.add_argument("--input", required=True, help="Result root produced by run_chapter3_physical_sift.sh")
    parser.add_argument("--output-dir", default="", help="Defaults to --input")
    parser.add_argument("--top-n", type=int, default=12, help="Maximum hotspot rows per source")
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_index_type(value: str, source: Path | None = None) -> str:
    raw = (value or "").lower()
    text = raw
    if source is not None:
        text += " " + str(source).lower()
    if "ivfflat" in text or "ivf_flat" in text or "ivf-flat" in text:
        return "IVF_FLAT"
    if "hnsw" in text:
        return "HNSW"
    return value.upper() if value else ""


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def find_files(root: Path, pattern: str) -> list[Path]:
    return sorted(root.rglob(pattern))


def extract_top_functions_from_row(row: dict[str, str], top_n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(1, top_n + 1):
        symbol = (row.get(f"top_func_{idx}_symbol", "") or "").strip()
        overhead = row.get(f"top_func_{idx}_overhead", "")
        if not symbol:
            continue
        rows.append(
            {
                "symbol": symbol,
                "overhead_pct": safe_float(overhead),
            }
        )
    return rows


def parse_perf_report(path: Path, top_n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = PERF_LINE_RE.match(line)
            if not match:
                continue
            overhead, command, shared_object, symbol_type, symbol = match.groups()
            symbol_name = symbol.strip().split("+")[0]
            if symbol_name.startswith("0x"):
                continue
            rows.append(
                {
                    "overhead_pct": float(overhead),
                    "command": command,
                    "shared_object": shared_object,
                    "symbol_type": symbol_type,
                    "symbol": symbol_name,
                    "source_file": str(path),
                }
            )
            if len(rows) >= top_n:
                break
    return rows


def collect_build_rows(root: Path, top_n: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    result_files = find_files(root, "results_all.csv")

    grouped: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {
        "execution_times": [],
        "functions": defaultdict(list),
        "source_files": set(),
    })

    for results_csv in result_files:
        if not results_csv.exists():
            continue
        rows = read_csv_rows(results_csv)
        for row in rows:
            index_type = normalize_index_type(row.get("index_type", ""), results_csv)
            dataset = row.get("dataset", "SIFT")
            key = (dataset, index_type)
            bucket = grouped[key]
            bucket["execution_times"].append(safe_float(row.get("execution_time", row.get("execution_time_s", ""))))
            bucket["source_files"].add(str(results_csv))

            perf_rows = extract_top_functions_from_row(row, top_n)
            if not perf_rows:
                source_dir = results_csv.parent
                report_candidates = find_files(source_dir, f"*{index_type.lower()}*.report")
                if not report_candidates:
                    report_candidates = find_files(source_dir, "*.report")
                if report_candidates:
                    perf_rows = parse_perf_report(report_candidates[0], top_n)

            for perf_row in perf_rows:
                bucket["functions"][perf_row["symbol"]].append(safe_float(perf_row["overhead_pct"]))

    for (dataset, index_type), bucket in sorted(grouped.items()):
        exec_times = bucket["execution_times"]
        avg_exec_time = round(sum(exec_times) / max(len(exec_times), 1), 3)
        function_items = [
            (symbol, sum(values) / max(len(values), 1))
            for symbol, values in bucket["functions"].items()
        ]
        function_items.sort(key=lambda item: (-item[1], item[0]))
        for rank, (symbol, overhead) in enumerate(function_items[:top_n], start=1):
            output.append(
                {
                    "dataset": dataset,
                    "index_type": index_type,
                    "rank": rank,
                    "function": symbol,
                    "overhead_pct": round(overhead, 6),
                    "execution_time_s": avg_exec_time,
                    "source_file": ";".join(sorted(bucket["source_files"])),
                }
            )
        manifest.append(
            {
                "artifact": BUILD_TABLE,
                "dataset": dataset,
                "index_type": index_type,
                "source_file": ";".join(sorted(bucket["source_files"])),
                "timestamp": "",
            }
        )
    return output, manifest


def summarize_instruction(raw_instruction: str) -> str:
    text = raw_instruction.strip()
    if not text:
        return ""
    return text.split()[0]


def collect_annotate_rows(root: Path, top_n: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    sources: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    annotate_files = find_files(root, "*vector_l2_squared_distance*.annotate.txt")
    if not annotate_files:
        annotate_files = find_files(root, "*.annotate.txt")

    for path in annotate_files:
        index_type = normalize_index_type("", path)
        stage = "query" if "query_" in str(path).lower() or "perf_record_ivfflat_" in path.name else "build"
        local_grouped: dict[tuple[str, str, str], float] = defaultdict(float)
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                match = ANNOTATE_LINE_RE.match(line)
                if not match:
                    continue
                overhead, instruction = match.groups()
                mnemonic = summarize_instruction(instruction)
                if not mnemonic:
                    continue
                key = (stage, index_type, mnemonic)
                local_grouped[key] += float(overhead)
                sources[key].add(str(path))
        for key, value in local_grouped.items():
            grouped[key] += value
            counts[key] += 1

    rows: list[dict[str, Any]] = []
    per_group: dict[tuple[str, str], list[tuple[str, float, set[str]]]] = defaultdict(list)
    for (stage, index_type, mnemonic), value in grouped.items():
        count = counts[(stage, index_type, mnemonic)] or 1
        per_group[(stage, index_type)].append((mnemonic, value / count, sources[(stage, index_type, mnemonic)]))

    for (stage, index_type), values in sorted(per_group.items()):
        for rank, (mnemonic, value, source_set) in enumerate(sorted(values, key=lambda item: -item[1])[:top_n], start=1):
            rows.append(
                {
                    "stage": stage,
                    "index_type": index_type,
                    "rank": rank,
                    "instruction": mnemonic,
                    "overhead_pct": round(value, 6),
                    "source_file": ";".join(sorted(source_set)),
                }
            )

    manifest = [
        {
            "artifact": ANNOTATE_TABLE,
            "dataset": "SIFT",
            "index_type": row["index_type"],
            "source_file": row["source_file"],
            "timestamp": "",
        }
        for row in rows[:1]
    ]
    return rows, manifest


def parse_function_calls(value: str) -> list[dict[str, Any]]:
    if not value or value == "[]":
        return []
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def collect_query_rows(root: Path, top_n: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    aggregate_csv = root / "aggregate_results.csv"
    if not aggregate_csv.exists():
        candidates = sorted(root.rglob("aggregate_results.csv"))
        aggregate_csv = candidates[0] if candidates else aggregate_csv
    if not aggregate_csv.exists():
        return [], []

    rows = read_csv_rows(aggregate_csv)
    normal_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    record_rows: dict[str, list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        index_type = normalize_index_type(row.get("index_type", ""))
        run_type = (row.get("run_type", "") or "").lower()
        if run_type == "normal":
            normal_rows[index_type].append(row)
        elif run_type == "record":
            record_rows[index_type].append(row)

    if not record_rows:
        for row in rows:
            index_type = normalize_index_type(row.get("index_type", ""))
            if row.get("function_calls"):
                record_rows[index_type].append(row)

    output: list[dict[str, Any]] = []
    all_index_types = sorted(set(normal_rows) | set(record_rows))
    for index_type in all_index_types:
        normal = normal_rows.get(index_type, [])
        record = record_rows.get(index_type, [])

        dataset = (normal[0].get("dataset") if normal else "") or (record[0].get("dataset") if record else "") or "sift-128-euclidean"
        concurrency = (normal[0].get("concurrency") if normal else "") or (record[0].get("concurrency") if record else "") or ""
        run_numbers = sorted({row.get("run_number", "") for row in normal if row.get("run_number", "")})
        run_number_text = ",".join(run_numbers)

        qps_values = [safe_float(row.get("throughput(qps)", "")) for row in normal if row.get("throughput(qps)", "") != ""]
        query_time_values = [safe_float(row.get("query_execution_time(s)", "")) for row in normal if row.get("query_execution_time(s)", "") != ""]

        function_acc: dict[str, list[float]] = defaultdict(list)
        for row in record:
            calls = parse_function_calls(row.get("function_calls", ""))
            for call in calls:
                symbol = call.get("Symbol", "")
                if not symbol:
                    continue
                function_acc[symbol].append(safe_float(call.get("Overhead", "")))

        function_items = [
            (symbol, sum(values) / max(len(values), 1))
            for symbol, values in function_acc.items()
        ]
        function_items.sort(key=lambda item: (-item[1], item[0]))

        if function_items:
            for rank, (symbol, overhead) in enumerate(function_items[:top_n], start=1):
                output.append(
                    {
                        "dataset": dataset,
                        "index_type": index_type,
                        "concurrency": concurrency,
                        "qps_normal": round(sum(qps_values) / max(len(qps_values), 1), 3) if qps_values else "",
                        "query_execution_time_s_normal": round(sum(query_time_values) / max(len(query_time_values), 1), 3) if query_time_values else "",
                        "run_number_normal": run_number_text,
                        "rank": rank,
                        "function": symbol,
                        "overhead_pct": round(overhead, 6),
                        "run_type_for_hotspot": "record",
                        "source_file": str(aggregate_csv),
                    }
                )
        elif normal:
            output.append(
                {
                    "dataset": dataset,
                    "index_type": index_type,
                    "concurrency": concurrency,
                    "qps_normal": round(sum(qps_values) / max(len(qps_values), 1), 3) if qps_values else "",
                    "query_execution_time_s_normal": round(sum(query_time_values) / max(len(query_time_values), 1), 3) if query_time_values else "",
                    "run_number_normal": run_number_text,
                    "rank": "",
                    "function": "",
                    "overhead_pct": "",
                    "run_type_for_hotspot": "",
                    "source_file": str(aggregate_csv),
                }
            )

    manifest = [
        {
            "artifact": QUERY_TABLE,
            "dataset": "SIFT",
            "index_type": index_type,
            "source_file": str(aggregate_csv),
            "timestamp": "",
        }
        for index_type in all_index_types
    ]
    return output, manifest


def collect_summary_rows(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    aggregate_csv = root / "aggregate_results.csv"
    if not aggregate_csv.exists():
        candidates = sorted(root.rglob("aggregate_results.csv"))
        aggregate_csv = candidates[0] if candidates else aggregate_csv
    if not aggregate_csv.exists():
        return [], []

    rows = read_csv_rows(aggregate_csv)
    grouped: dict[tuple[str, str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (
            row.get("dataset", ""),
            normalize_index_type(row.get("index_type", "")),
            row.get("concurrency", ""),
            (row.get("run_type", "") or "").lower(),
        )
        grouped[key]["total_execution_time_s"].append(safe_float(row.get("total_execution_time(s)", "")))
        grouped[key]["query_execution_time_s"].append(safe_float(row.get("query_execution_time(s)", "")))
        grouped[key]["throughput_qps"].append(safe_float(row.get("throughput(qps)", "")))

    summary: list[dict[str, Any]] = []
    for (dataset, index_type, concurrency, run_type), metrics in sorted(grouped.items()):
        summary.append(
            {
                "dataset": dataset,
                "index_type": index_type,
                "concurrency": concurrency,
                "run_type": run_type,
                "total_execution_time_s": round(sum(metrics["total_execution_time_s"]) / max(len(metrics["total_execution_time_s"]), 1), 3),
                "query_execution_time_s": round(sum(metrics["query_execution_time_s"]) / max(len(metrics["query_execution_time_s"]), 1), 3),
                "throughput_qps": round(sum(metrics["throughput_qps"]) / max(len(metrics["throughput_qps"]), 1), 3),
                "source_file": str(aggregate_csv),
            }
        )
    manifest = [
        {
            "artifact": "第三章物理机汇总.csv",
            "dataset": "SIFT",
            "index_type": "",
            "source_file": str(aggregate_csv),
            "timestamp": "",
        }
    ]
    return summary, manifest


def run() -> int:
    args = parse_args()
    root = Path(args.input)
    if not root.exists():
        raise SystemExit(f"missing input directory: {root}")
    output_dir = Path(args.output_dir) if args.output_dir else root
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []

    build_rows, build_manifest = collect_build_rows(root, args.top_n)
    if build_rows:
        write_csv(output_dir / BUILD_TABLE, build_rows, ["dataset", "index_type", "rank", "function", "overhead_pct", "execution_time_s", "source_file"])
        manifest_rows.extend(build_manifest)

    annotate_rows, annotate_manifest = collect_annotate_rows(root, args.top_n)
    if annotate_rows:
        write_csv(output_dir / ANNOTATE_TABLE, annotate_rows, ["stage", "index_type", "rank", "instruction", "overhead_pct", "source_file"])
        manifest_rows.extend(annotate_manifest)

    query_rows, query_manifest = collect_query_rows(root, args.top_n)
    if query_rows:
        write_csv(
            output_dir / QUERY_TABLE,
            query_rows,
            [
                "dataset",
                "index_type",
                "concurrency",
                "qps_normal",
                "query_execution_time_s_normal",
                "run_number_normal",
                "rank",
                "function",
                "overhead_pct",
                "run_type_for_hotspot",
                "source_file",
            ],
        )
        manifest_rows.extend(query_manifest)

    summary_rows, summary_manifest = collect_summary_rows(root)
    if summary_rows:
        write_csv(
            output_dir / "第三章物理机汇总.csv",
            summary_rows,
            [
                "dataset",
                "index_type",
                "concurrency",
                "run_type",
                "total_execution_time_s",
                "query_execution_time_s",
                "throughput_qps",
                "source_file",
            ],
        )
        manifest_rows.extend(summary_manifest)

    if manifest_rows:
        write_csv(output_dir / MANIFEST_TABLE, manifest_rows, ["artifact", "dataset", "index_type", "source_file", "timestamp"])

    print(f"Aggregated physical results into {output_dir}")
    print(f"build_rows={len(build_rows)} annotate_rows={len(annotate_rows)} query_rows={len(query_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
