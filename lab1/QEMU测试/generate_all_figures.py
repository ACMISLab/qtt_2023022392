#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Chapter 3 QEMU figures from aggregated CSV artifacts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Chapter 3 QEMU result figures.")
    parser.add_argument("--input-dir", required=True, help="Directory containing aggregated QEMU CSV files.")
    parser.add_argument("--output-dir", default="", help="Defaults to <input-dir>/png.")
    return parser.parse_args()


def run_child(args: list[str]) -> None:
    print("+ " + " ".join(args))
    subprocess.run(args, check=True)


def run() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise SystemExit(f"missing input directory: {input_dir}")
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / "png"
    output_dir.mkdir(parents=True, exist_ok=True)

    script_dir = Path(__file__).resolve().parent
    speedup_csv = input_dir / "图3-1_索引向量化加速比.csv"
    phase_csv = input_dir / "各ISA执行阶段耗时占比.csv"

    generated: list[Path] = []
    if speedup_csv.exists():
        output = output_dir / "索引向量化加速比_组合.png"
        run_child([sys.executable, str(script_dir / "qemu_speedup_draw.py"), "--input", str(speedup_csv), "--output", str(output)])
        generated.append(output)
    else:
        print(f"skip Figure 3-1: missing {speedup_csv}")

    if phase_csv.exists():
        output = output_dir / "各ISA执行阶段耗时占比.png"
        run_child([sys.executable, str(script_dir / "qemu_phase_draw.py"), "--input", str(phase_csv), "--output", str(output)])
        generated.append(output)
    else:
        print(f"skip Figure 3-2: missing {phase_csv}")

    if not generated:
        raise SystemExit("no figures generated")

    print("Generated figures:")
    for path in generated:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
