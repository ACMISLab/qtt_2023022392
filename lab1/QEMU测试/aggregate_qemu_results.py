#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate Chapter 3 QEMU timing and perf evidence CSV files."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


PERF_LINE_RE = re.compile(r"^\s*(\d+\.\d+)%\s+(\S+)\s+(\S+)\s+\[(\.|k)\]\s+(.*)$")


FUNCTION_CATEGORIES = {
    "运算": {
        "float32_muladd",
        "float32_sub",
        "float32_add",
        "float32_mul",
        "float32_hs_compare",
        "helper_vfp_muladds",
        "helper_vfp_subs",
        "helper_vfp_cmpes_a64",
        "helper_vfmacc_vv_w",
        "helper_vfsub_vv_w",
        "helper_vsetvl",
        "helper_set_rounding_mode",
        "helper_fmadd_s",
        "helper_fadd_s",
        "helper_fsub_s",
        "helper_fle_s",
        "helper_flt_s",
        "helper_addps_ymm",
        "helper_mulps_ymm",
        "helper_subps_ymm",
        "helper_addps_xmm",
        "helper_addss",
        "helper_mulss",
        "helper_subss",
    },
    "内存管理": {
        "get_phys_addr_nogpc",
        "get_phys_addr",
        "probe_access_internal",
        "probe_access_full_mmu",
        "mmu_lookup",
        "mmu_lookup1",
        "address_space_translate_internal",
        "address_space_translate_for_iotlb",
        "tlb_set_page_full",
        "victim_tlb_hit",
        "get_page_addr_code_hostp",
        "memory_region_get_ram_ptr",
        "qemu_ram_block_from_host",
        "do_ld_8",
        "do_ld4_mmu",
        "do_ld16_mmu",
        "do_ld1_mmu",
        "cpu_ldl_le_data_ra",
        "cpu_ldsb_data_ra",
        "cpu_stb_data_ra",
        "helper_vle32_v",
        "helper_stb_mmu",
        "mmu_translate",
        "vext_ldst_us",
        "vext_set_elems_1s",
        "lde_w",
        "lde_b",
        "riscv_cpu_tlb_fill",
        "riscv_cpu_mmu_index",
    },
    "翻译块管理": {
        "helper_lookup_tb_ptr",
        "tb_htable_lookup",
        "tb_lookup_cmp",
        "cpu_get_tb_cpu_state",
        "regime_translation_disabled",
        "tcg_flush_jmp_cache",
        "cpu_exec_loop",
        "rebuild_hflags_a64",
    },
    "其他": {
        "qht_lookup_custom",
        "gic_update_internal",
        "object_dynamic_cast_assert",
        "__fget",
        "fput",
        "enqueue_entity",
        "dequeue_entity",
        "resched_curr",
        "update_curr",
        "futex_wake",
        "_raw_spin_lock",
        "_raw_spin_lock_irqsave",
        "_raw_spin_unlock_irqrestore",
        "qemu_mutex_lock_impl",
    },
}


TABLE_37_FUNCTIONS = {
    "mmu_lookup": "地址转换",
    "mmu_lookup1": "地址转换",
    "vext_ldst_us": "向量加载",
    "do_ld4_mmu": "向量加载",
    "cpu_ldl_le_data_ra": "向量加载",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate QEMU results into Chapter 3 CSV artifacts.")
    parser.add_argument("--input", required=True, help="Input result directory, or glob such as results_qemu_*.")
    parser.add_argument("--output-dir", default="", help="Defaults to input directory when it is a directory.")
    parser.add_argument("--min-perf-percent", type=float, default=0.1)
    return parser.parse_args()


def resolve_inputs(pattern: str) -> list[Path]:
    matches = sorted(Path.cwd().glob(pattern)) if any(ch in pattern for ch in "*?[]") else [Path(pattern)]
    return [path for path in matches if path.exists()]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_index_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str, str, str]] = set()
    for base in paths:
        candidates = []
        if base.is_dir():
            candidates.extend(base.glob("results_all.csv"))
            candidates.extend(base.glob("raw/*_results_all.csv"))
        elif base.name.endswith(".csv"):
            candidates.append(base)
        for csv_path in candidates:
            for row in read_csv_rows(csv_path):
                key = (
                    row.get("arch", ""),
                    row.get("dataset", ""),
                    row.get("index_type", ""),
                    row.get("mode", ""),
                    row.get("run_index", ""),
                    row.get("execution_time", ""),
                )
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
    return rows


def aggregate_times(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    labels: dict[tuple[str, str, str, str], str] = {}
    for row in rows:
        try:
            value = float(row.get("execution_time", ""))
        except ValueError:
            continue
        key = (row.get("dataset", ""), row.get("index_type", ""), row.get("arch", ""), row.get("mode", ""))
        grouped[key].append(value)
        labels[key] = row.get("arch_label", row.get("arch", ""))

    output: list[dict[str, object]] = []
    for key, values in sorted(grouped.items()):
        dataset, index_type, arch, mode = key
        output.append(
            {
                "dataset": dataset,
                "index_type": index_type,
                "arch": arch,
                "arch_label": labels[key],
                "mode": mode,
                "runs": len(values),
                "mean_execution_time": round(statistics.mean(values), 6),
                "min_execution_time": round(min(values), 6),
                "max_execution_time": round(max(values), 6),
            }
        )
    return output


def speedup_rows(summary_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_key: dict[tuple[str, str, str], dict[str, dict[str, object]]] = defaultdict(dict)
    for row in summary_rows:
        by_key[(str(row["dataset"]), str(row["index_type"]), str(row["arch"]))][str(row["mode"])] = row

    output = []
    for (dataset, index_type, arch), modes in sorted(by_key.items()):
        if "scalar" not in modes or "vector" not in modes:
            continue
        scalar = float(modes["scalar"]["mean_execution_time"])
        vector = float(modes["vector"]["mean_execution_time"])
        output.append(
            {
                "dataset": dataset,
                "index_type": index_type,
                "arch": arch,
                "arch_label": modes["vector"].get("arch_label", arch),
                "scalar_time_s": round(scalar, 6),
                "vector_time_s": round(vector, 6),
                "speedup": round(scalar / vector, 6) if vector > 0 else "",
            }
        )
    return output


def table_36_rows(speedups: list[dict[str, object]], dataset: str = "NYTimes") -> list[dict[str, object]]:
    selected = [row for row in speedups if row["dataset"] == dataset and row["index_type"] == "hnsw"]
    if not selected:
        selected = [row for row in speedups if row["dataset"] == "SMOKE"]
    return [
        {
            "架构": row["arch_label"],
            "标量模式/s": row["scalar_time_s"],
            "向量化模式/s": row["vector_time_s"],
            "向量化加速比": row["speedup"],
            "dataset": row["dataset"],
            "index_type": row["index_type"],
        }
        for row in selected
    ]


def categorize(symbol: str) -> str:
    short = symbol.split()[-1].strip()
    short = short.split("+")[0]
    for category, names in FUNCTION_CATEGORIES.items():
        if short in names:
            return category
    return "未分类"


def collect_perf_rows(paths: list[Path], min_percent: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    candidates: list[Path] = []
    for base in paths:
        if base.is_dir():
            candidates.extend(base.rglob("*.report"))
            candidates.extend(base.rglob("*.txt"))
        elif base.suffix in {".report", ".txt"}:
            candidates.append(base)

    unique_candidates = sorted(set(candidates))
    report_stems = {path.with_suffix("") for path in unique_candidates if path.suffix == ".report"}
    for path in unique_candidates:
        if path.suffix == ".txt" and path.with_suffix("") in report_stems:
            continue
        if not path.exists():
            continue
        filename = path.name
        arch = "RISC-V" if "riscv" in filename.lower() or "rv" in filename.lower() else ""
        method = "vector" if "vector" in filename.lower() or "auto" in filename.lower() else "perf"
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                match = PERF_LINE_RE.match(line)
                if not match:
                    continue
                percent, command, shared_object, symbol_type, symbol = match.groups()
                value = float(percent)
                if value < min_percent:
                    continue
                symbol_name = symbol.strip().split("+")[0]
                if symbol_name.startswith("0x"):
                    continue
                rows.append(
                    {
                        "架构": arch or "unknown",
                        "方式": method,
                        "函数名": symbol_name,
                        "占比": value,
                        "命令": command,
                        "共享对象": shared_object,
                        "符号类型": symbol_type,
                        "来源文件": str(path),
                    }
                )
    rows.sort(key=lambda row: (str(row["架构"]), str(row["方式"]), -float(row["占比"])))
    return rows


def add_perf_categories(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for row in rows:
        new_row = dict(row)
        new_row["类别"] = categorize(str(row["函数名"]))
        output.append(new_row)
    return output


def perf_stats(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in rows:
        grouped[(str(row["架构"]), str(row["方式"]))][str(row["类别"])] += float(row["占比"])
    output = []
    for (arch, method), values in sorted(grouped.items()):
        output.append(
            {
                "架构": arch,
                "方式": method,
                "计算占比": round(values.get("运算", 0.0), 6),
                "内存相关操作占比": round(values.get("内存管理", 0.0), 6),
                "翻译块管理占比": round(values.get("翻译块管理", 0.0), 6),
                "其他占比": round(values.get("其他", 0.0), 6),
                "未分类占比": round(values.get("未分类", 0.0), 6),
                "总占比": round(sum(values.values()), 6),
            }
        )
    return output


def table_37(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    best: dict[str, float] = defaultdict(float)
    for row in rows:
        name = str(row["函数名"])
        if name in TABLE_37_FUNCTIONS:
            best[name] += float(row["占比"])
    output = [
        {"类别": TABLE_37_FUNCTIONS[name], "代表函数": name, "占比/%": round(value, 6)}
        for name, value in sorted(best.items(), key=lambda item: -item[1])
    ]
    total = sum(best.values())
    if output:
        output.append({"类别": "合计", "代表函数": "内存操作相关函数", "占比/%": round(total, 6)})
    return output


def phase_rows(stats_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for row in stats_rows:
        total = float(row.get("总占比", 0) or 0)
        if total <= 0:
            continue
        output.extend(
            [
                {"架构": row["架构"], "方式": row["方式"], "阶段": "向量计算", "占比": round(float(row["计算占比"]) / total * 100, 6)},
                {"架构": row["架构"], "方式": row["方式"], "阶段": "内存操作", "占比": round(float(row["内存相关操作占比"]) / total * 100, 6)},
                {"架构": row["架构"], "方式": row["方式"], "阶段": "指令解码", "占比": round(float(row["翻译块管理占比"]) / total * 100, 6)},
            ]
        )
    return output


def aggregate(input_paths: list[Path], output_dir: Path, min_percent: float) -> None:
    index_rows = collect_index_rows(input_paths)
    if index_rows:
        write_csv(output_dir / "combined_index_results.csv", index_rows, list(index_rows[0].keys()))
        summary = aggregate_times(index_rows)
        write_csv(
            output_dir / "index_time_summary.csv",
            summary,
            ["dataset", "index_type", "arch", "arch_label", "mode", "runs", "mean_execution_time", "min_execution_time", "max_execution_time"],
        )
        speedups = speedup_rows(summary)
        write_csv(
            output_dir / "图3-1_索引向量化加速比.csv",
            speedups,
            ["dataset", "index_type", "arch", "arch_label", "scalar_time_s", "vector_time_s", "speedup"],
        )
        table36 = table_36_rows(speedups)
        table36_name = "表3-6_NYTimes.csv" if any(row.get("dataset") == "NYTimes" for row in table36) else "表3-6_smoke等价.csv"
        write_csv(output_dir / table36_name, table36, ["架构", "标量模式/s", "向量化模式/s", "向量化加速比", "dataset", "index_type"])

    perf_rows = collect_perf_rows(input_paths, min_percent)
    if perf_rows:
        write_csv(output_dir / "性能分析结果.csv", perf_rows, ["架构", "方式", "函数名", "占比", "命令", "共享对象", "符号类型", "来源文件"])
        perf_with_cat = add_perf_categories(perf_rows)
        write_csv(output_dir / "性能分析结果_带类别.csv", perf_with_cat, ["架构", "方式", "函数名", "占比", "命令", "共享对象", "符号类型", "来源文件", "类别"])
        stats = perf_stats(perf_with_cat)
        write_csv(output_dir / "性能分析统计.csv", stats, ["架构", "方式", "计算占比", "内存相关操作占比", "翻译块管理占比", "其他占比", "未分类占比", "总占比"])
        write_csv(output_dir / "表3-7_RISC-V向量化热点.csv", table_37(perf_rows), ["类别", "代表函数", "占比/%"])
        write_csv(output_dir / "各ISA执行阶段耗时占比.csv", phase_rows(stats), ["架构", "方式", "阶段", "占比"])


def run() -> int:
    args = parse_args()
    inputs = resolve_inputs(args.input)
    if not inputs:
        print(f"error: no input matched {args.input}", file=sys.stderr)
        return 2
    output_dir = Path(args.output_dir) if args.output_dir else (inputs[0] if inputs[0].is_dir() else inputs[0].parent)
    aggregate(inputs, output_dir, args.min_perf_percent)
    print(f"Aggregated QEMU results into {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
