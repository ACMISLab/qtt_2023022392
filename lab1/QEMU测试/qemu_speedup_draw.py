#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Draw Figure 3-1 from QEMU vectorization speedup CSV data."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw QEMU index vectorization speedup figure.")
    parser.add_argument("--input", default="图3-1_索引向量化加速比.csv")
    parser.add_argument("--output", default="索引向量化加速比_组合.png")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run() -> int:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"missing input CSV: {input_path}")
    rows = [row for row in read_rows(input_path) if row.get("speedup")]
    if not rows:
        raise SystemExit(f"empty speedup data: {input_path}")

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required for qemu_speedup_draw.py") from exc

    dataset_order = ["NYTimes", "SIFT1M", "GloVe1M", "DEEP1M", "GIST1M", "SMOKE"]
    arch_order = ["x86", "arm", "rv"]
    arch_labels = {"x86": "x86", "arm": "ARM", "rv": "RISC-V", "riscv": "RISC-V"}
    colors = {"x86": "#4c78a8", "arm": "#54a24b", "rv": "#e45756", "riscv": "#e45756"}

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("index_type", "")].append(row)

    index_types = [idx for idx in ["hnsw", "ivfflat"] if idx in grouped]
    index_types.extend(sorted(set(grouped) - set(index_types)))
    if not index_types:
        raise SystemExit("no index_type data found")

    fig, axes = plt.subplots(len(index_types), 1, figsize=(10, 4.2 * len(index_types)), dpi=160, squeeze=False)
    for axis, index_type in zip(axes.flatten(), index_types):
        index_rows = grouped[index_type]
        datasets = sorted(
            {row["dataset"] for row in index_rows},
            key=lambda item: dataset_order.index(item) if item in dataset_order else len(dataset_order),
        )
        x_positions = list(range(len(datasets)))
        width = 0.24
        for arch_idx, arch in enumerate(arch_order):
            arch_rows = {row["dataset"]: row for row in index_rows if row.get("arch") == arch}
            values = [float(arch_rows[dataset]["speedup"]) if dataset in arch_rows else 0.0 for dataset in datasets]
            offsets = [x + (arch_idx - 1) * width for x in x_positions]
            axis.bar(offsets, values, width=width, label=arch_labels.get(arch, arch), color=colors.get(arch, "#777777"))

        axis.axhline(1.0, color="#444444", linewidth=1.0, linestyle="--")
        axis.set_xticks(x_positions, datasets)
        axis.set_ylabel("Vectorization speedup")
        axis.set_title(index_type.upper())
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        axis.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))

    fig.tight_layout()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
