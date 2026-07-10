#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect host-side perf evidence for the RISC-V QEMU vector path.

Timing experiments are kept out of this script. The output is used only for
hotspot attribution in Chapter 3.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class CommandResult:
    stdout: str
    stderr: str
    returncode: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run host-side perf record/report for RISC-V QEMU.")
    parser.add_argument("--ssh-host", default=os.environ.get("QEMU_SSH_HOST", "L20x1"))
    parser.add_argument("--output-dir", default="", help="Defaults to results_qemu_perf_<timestamp>.")
    parser.add_argument("--duration", type=int, default=10)
    parser.add_argument("--frequency", type=int, default=1999)
    parser.add_argument("--arch", default="rv", choices=["rv"], help="Only RISC-V QEMU perf attribution is supported.")
    parser.add_argument("--remote-qemu-pattern", default="qemu-system-riscv64")
    parser.add_argument("--symbol", default="", help="Optional perf report --symbol filter.")
    parser.add_argument("--sudo", default=os.environ.get("QEMU_PERF_SUDO", "sudo"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local", action="store_true", help="Run on current host instead of ssh-host.")
    return parser.parse_args()


def quote_cmd(parts: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def host_shell(cmd: str, args: argparse.Namespace) -> list[str]:
    if args.local:
        return ["bash", "-lc", cmd]
    return ["ssh", args.ssh_host, cmd]


def run_host(cmd: str, args: argparse.Namespace, check: bool = True) -> CommandResult:
    full_cmd = host_shell(cmd, args)
    print("+ " + quote_cmd(full_cmd))
    if args.dry_run:
        return CommandResult("", "", 0)
    proc = subprocess.run(full_cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, full_cmd, proc.stdout, proc.stderr)
    return CommandResult(proc.stdout, proc.stderr, proc.returncode)


def make_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    return Path(f"results_qemu_perf_{datetime.now().strftime('%Y%m%d_%H%M%S')}")


def remote_perf_script(output_dir: str, args: argparse.Namespace) -> str:
    data_file = f"{output_dir}/riscv_auto.data"
    report_file = f"{output_dir}/riscv_auto.report"
    txt_file = f"{output_dir}/riscv_auto.txt"
    symbol_args = f" --symbol {shlex.quote(args.symbol)}" if args.symbol else ""
    sudo_bin = shlex.quote(args.sudo)
    pattern = shlex.quote(args.remote_qemu_pattern)
    return f"""set -euo pipefail
mkdir -p {shlex.quote(output_dir)}
PID="$(pgrep -f {pattern} | head -n 1 || true)"
if [ -z "$PID" ]; then
  echo "No RISC-V QEMU process matched {args.remote_qemu_pattern}" >&2
  exit 1
fi
echo "RISC-V QEMU PID: $PID" | tee {shlex.quote(txt_file)}
{sudo_bin} perf record -g -F {int(args.frequency)} -p "$PID" -o {shlex.quote(data_file)} -- sleep {int(args.duration)}
{sudo_bin} perf report --stdio --no-children -i {shlex.quote(data_file)}{symbol_args} > {shlex.quote(report_file)}
cp {shlex.quote(report_file)} {shlex.quote(txt_file)}
test -s {shlex.quote(data_file)}
test -s {shlex.quote(report_file)}
echo "perf_data={data_file}"
echo "perf_report={report_file}"
echo "perf_txt={txt_file}"
"""


def run() -> int:
    args = parse_args()
    output_dir = make_output_dir(args)
    script = remote_perf_script(str(output_dir), args)
    run_host(script, args)
    print(f"Perf attribution files written to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
