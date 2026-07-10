#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Draw Figure 3-2 from aggregated QEMU phase-ratio CSV data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw QEMU execution phase ratio figure.")
    parser.add_argument("--input", default="各ISA执行阶段耗时占比.csv")
    parser.add_argument("--output", default="各ISA执行阶段耗时占比.png")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run() -> int:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"missing input CSV: {input_path}")
    rows = read_rows(input_path)
    if not rows:
        raise SystemExit(f"empty input CSV: {input_path}")

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required for qemu_phase_draw.py") from exc

    phases = ["向量计算", "内存操作", "指令解码"]
    phase_labels = {
        "向量计算": "Vector compute",
        "内存操作": "Memory",
        "指令解码": "Decode",
    }
    labels = sorted({row["架构"] for row in rows})
    values = {label: {phase: 0.0 for phase in phases} for label in labels}
    for row in rows:
        if row.get("阶段") in phases:
            values[row["架构"]][row["阶段"]] = float(row.get("占比") or 0)

    x = range(len(labels))
    bottom = [0.0] * len(labels)
    colors = {
        "向量计算": "#4c78a8",
        "内存操作": "#f58518",
        "指令解码": "#54a24b",
    }

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=160)
    for phase in phases:
        heights = [values[label][phase] for label in labels]
        ax.bar(list(x), heights, bottom=bottom, label=phase_labels[phase], color=colors[phase])
        bottom = [a + b for a, b in zip(bottom, heights)]

    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Ratio/%")
    ax.set_ylim(0, max(100, max(bottom) * 1.1))
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
