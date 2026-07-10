#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run Chapter 3 QEMU index-build timing experiments.

This runner records normal wall-clock timing only. It intentionally does not
call perf, so timing data is not polluted by sampling overhead.
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from qemu_sql_templates import (
    ARCH_LABELS,
    ARCH_SSH_PORTS,
    DATASETS,
    SCALAR_OPTFLAGS,
    VECTOR_OPTFLAGS,
    init_sql,
    index_sql,
    parse_arch_list,
    parse_dataset_list,
    parse_index_list,
    smoke_create_sql,
    smoke_index_sql,
)


CSV_COLUMNS = [
    "timestamp",
    "arch",
    "arch_label",
    "dataset",
    "index_type",
    "mode",
    "run_index",
    "execution_time",
    "table",
    "row_count",
    "pg_database",
    "pg_user",
    "vm_ssh_port",
    "optflags",
]


@dataclass(frozen=True)
class CommandResult:
    stdout: str
    stderr: str
    returncode: int


def parse_modes(raw: str) -> list[str]:
    modes: list[str] = []
    for part in raw.replace(";", ",").replace(" ", ",").split(","):
        if not part.strip():
            continue
        mode = part.strip().lower()
        if mode not in {"scalar", "vector"}:
            raise ValueError("modes must be scalar, vector, or both")
        modes.append(mode)
    if not modes:
        raise ValueError("No modes selected")
    return modes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run normal QEMU index-build experiments through L20x1.")
    parser.add_argument("--ssh-host", default=os.environ.get("QEMU_SSH_HOST", "L20x1"))
    parser.add_argument("--remote-root", default=os.environ.get("QEMU_REMOTE_ROOT", str(Path.home() / "riscv" / "lab1" / "QEMU测试")))
    parser.add_argument("--output-dir", default="", help="Result directory. Defaults to results_qemu_<timestamp>.")
    parser.add_argument("--arch", default="all", help="x86,arm,rv,all or comma separated list.")
    parser.add_argument("--datasets", default="all", help="Dataset list or all. Ignored by --smoke.")
    parser.add_argument("--index-types", default="hnsw,ivfflat")
    parser.add_argument("--modes", default="scalar,vector")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--concurrent", type=int, default=0, help="max_parallel_maintenance_workers value.")
    parser.add_argument("--smoke", action="store_true", help="Run tiny qemu_smoke_128_vec HNSW build on each arch.")
    parser.add_argument("--smoke-rows", type=int, default=1000)
    parser.add_argument("--smoke-dim", type=int, default=128)
    parser.add_argument("--vm-user", default=os.environ.get("QEMU_VM_USER", "ubuntu"))
    parser.add_argument("--pg-db", default=os.environ.get("QEMU_PG_DB", "lab1"))
    parser.add_argument("--pg-user", default=os.environ.get("QEMU_PG_USER", "postgres"))
    parser.add_argument("--psql-bin", default=os.environ.get("QEMU_PSQL_BIN", "psql"))
    parser.add_argument("--prepare-pgvector", action="store_true", help="Copy and rebuild pgvector inside each VM before each scalar/vector mode.")
    parser.add_argument("--pgvector-host-path", default=os.environ.get("QEMU_PGVECTOR_HOST_PATH", str(Path.home() / "riscv" / "lab1" / "pgvector")))
    parser.add_argument("--guest-pgvector-dir", default=os.environ.get("QEMU_GUEST_PGVECTOR_DIR", "/tmp/lab1_pgvector"))
    parser.add_argument("--pg-config", default=os.environ.get("QEMU_PG_CONFIG", "pg_config"))
    parser.add_argument("--make-jobs", default=os.environ.get("QEMU_MAKE_JOBS", "$(nproc)"))
    parser.add_argument("--ssh-options", default="-o BatchMode=yes -o StrictHostKeyChecking=accept-new")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local", action="store_true", help="Run commands on current host instead of ssh-host.")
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


def vm_ssh_prefix(arch: str, args: argparse.Namespace) -> str:
    options = args.ssh_options.strip()
    opt = f"{options} " if options else ""
    return f"ssh {opt}-p {ARCH_SSH_PORTS[arch]} {shlex.quote(args.vm_user)}@localhost"


def vm_scp_target(arch: str, remote_path: str, args: argparse.Namespace) -> str:
    return f"{args.vm_user}@localhost:{remote_path}"


def vm_scp_base(arch: str, args: argparse.Namespace) -> str:
    options = args.ssh_options.strip()
    opt = f"{options} " if options else ""
    return f"scp {opt}-P {ARCH_SSH_PORTS[arch]}"


def guest_bash(arch: str, script: str, args: argparse.Namespace) -> str:
    quoted = shlex.quote(script)
    return f"{vm_ssh_prefix(arch, args)} bash -lc {quoted}"


def psql_script(script: str, args: argparse.Namespace, tuples_only: bool = False) -> str:
    flags = "-v ON_ERROR_STOP=1"
    if tuples_only:
        flags += " -At"
    return (
        f"sudo -u {shlex.quote(args.pg_user)} {shlex.quote(args.psql_bin)} "
        f"{flags} -d {shlex.quote(args.pg_db)} -c {shlex.quote(script)}"
    )


def check_vm_and_postgres(arch: str, args: argparse.Namespace) -> None:
    script = "\n".join(
        [
            "set -euo pipefail",
            "uname -m",
            "gcc --version | head -n 1 || true",
            psql_script(
                "CREATE EXTENSION IF NOT EXISTS vector;\n"
                "SELECT extversion FROM pg_extension WHERE extname = 'vector';",
                args,
                tuples_only=True,
            ),
        ]
    )
    run_host(guest_bash(arch, script, args), args)


def sql_one_line(sql_text: str) -> str:
    return " ".join(line.strip() for line in sql_text.strip().splitlines() if line.strip())


def mode_optflags(arch: str, mode: str) -> str:
    return VECTOR_OPTFLAGS.get(arch, "") if mode == "vector" else SCALAR_OPTFLAGS.get(arch, "")


def mode_pg_cflags(mode: str) -> str:
    if mode == "scalar":
        return "-O2 -g -fno-tree-vectorize"
    return "-O2 -g -ftree-vectorize -fassociative-math -fno-signed-zeros -fno-trapping-math"


def prepare_pgvector(arch: str, mode: str, args: argparse.Namespace) -> None:
    optflags = mode_optflags(arch, mode)
    pg_cflags = mode_pg_cflags(mode)
    script = "\n".join(
        [
            "set -euo pipefail",
            f"rm -rf {shlex.quote(args.guest_pgvector_dir)}",
            f"mkdir -p {shlex.quote(args.guest_pgvector_dir)}",
        ]
    )
    run_host(guest_bash(arch, script, args), args)

    copy_cmd = (
        f"{vm_scp_base(arch, args)} -r "
        f"{shlex.quote(args.pgvector_host_path.rstrip('/') + '/.')} "
        f"{shlex.quote(vm_scp_target(arch, args.guest_pgvector_dir + '/', args))}"
    )
    run_host(copy_cmd, args)

    build_script = "\n".join(
        [
            "set -euo pipefail",
            f"cd {shlex.quote(args.guest_pgvector_dir)}",
            "make clean || true",
            (
                f"make PG_CONFIG={shlex.quote(args.pg_config)} "
                f"PG_CFLAGS={shlex.quote(pg_cflags)} "
                f"OPTFLAGS={shlex.quote(optflags)} -j{args.make_jobs}"
            ),
            (
                f"sudo make PG_CONFIG={shlex.quote(args.pg_config)} "
                f"PG_CFLAGS={shlex.quote(pg_cflags)} "
                f"OPTFLAGS={shlex.quote(optflags)} install -j{args.make_jobs}"
            ),
            psql_script("CREATE EXTENSION IF NOT EXISTS vector;", args),
        ]
    )
    run_host(guest_bash(arch, build_script, args), args)


def build_guest_script(arch: str, dataset: str, index_type: str, mode: str, run_index: int, args: argparse.Namespace) -> str:
    now_sql = "SELECT extract(epoch FROM clock_timestamp());"
    if args.smoke:
        table = "qemu_smoke_128_vec"
        prepare_sql = smoke_create_sql(table=table, rows=args.smoke_rows, dim=args.smoke_dim)
        build_sql = smoke_index_sql(index_type, table=table, concurrent=args.concurrent)
        count_sql = f"SELECT count(*) FROM {table};"
    else:
        spec = DATASETS[dataset]
        table = spec.table
        prepare_sql = "CREATE EXTENSION IF NOT EXISTS vector;\n" + init_sql(table)
        build_sql = index_sql(dataset, index_type, concurrent=args.concurrent)
        count_sql = f"SELECT count(*) FROM {table};"

    optflags = mode_optflags(arch, mode)
    return "\n".join(
        [
            "set -euo pipefail",
            psql_script(prepare_sql, args),
            "START_TS=$(" + psql_script(now_sql, args, tuples_only=True) + ")",
            psql_script(build_sql, args),
            "END_TS=$(" + psql_script(now_sql, args, tuples_only=True) + ")",
            "ROW_COUNT=$(" + psql_script(count_sql, args, tuples_only=True) + ")",
            "EXEC_TIME=$(python3 -c 'from decimal import Decimal; import sys; print(Decimal(sys.argv[2])-Decimal(sys.argv[1]))' \"$START_TS\" \"$END_TS\")",
        ]
    ) + "\n" + (
        "printf 'QEMU_RESULT,%s,%s,%s,%s,%s,%s,%s,%s\\n' "
        f"{shlex.quote(datetime.now().isoformat(timespec='seconds'))} "
        f"{shlex.quote(arch)} {shlex.quote(dataset)} {shlex.quote(index_type)} "
        f"{shlex.quote(mode)} {run_index} \"$EXEC_TIME\" \"$ROW_COUNT\"\n"
        f"# optflags: {optflags}\n"
        f"# sql: {sql_one_line(build_sql)}\n"
    )


def run_single(arch: str, dataset: str, index_type: str, mode: str, run_index: int, args: argparse.Namespace) -> dict[str, str]:
    script = build_guest_script(arch, dataset, index_type, mode, run_index, args)
    result = run_host(guest_bash(arch, script, args), args)
    if args.dry_run:
        return make_row(arch, dataset, index_type, mode, run_index, "0", "0", args)

    data_line = ""
    for line in result.stdout.splitlines()[::-1]:
        parts = line.split(",")
        if len(parts) == 9 and parts[0] == "QEMU_RESULT" and parts[2] == arch and parts[4] == index_type:
            data_line = line
            break
    if not data_line:
        raise RuntimeError(f"Unable to parse result line for {arch}/{dataset}/{index_type}/{mode}")
    _, timestamp, _, _, _, _, _, execution_time, row_count = data_line.split(",", 8)
    return make_row(arch, dataset, index_type, mode, run_index, execution_time, row_count, args, timestamp=timestamp)


def make_row(
    arch: str,
    dataset: str,
    index_type: str,
    mode: str,
    run_index: int,
    execution_time: str,
    row_count: str,
    args: argparse.Namespace,
    timestamp: str | None = None,
) -> dict[str, str]:
    table = "qemu_smoke_128_vec" if args.smoke else DATASETS[dataset].table
    return {
        "timestamp": timestamp or datetime.now().isoformat(timespec="seconds"),
        "arch": arch,
        "arch_label": ARCH_LABELS[arch],
        "dataset": dataset,
        "index_type": index_type,
        "mode": mode,
        "run_index": str(run_index),
        "execution_time": str(execution_time),
        "table": table,
        "row_count": str(row_count),
        "pg_database": args.pg_db,
        "pg_user": args.pg_user,
        "vm_ssh_port": str(ARCH_SSH_PORTS[arch]),
        "optflags": mode_optflags(arch, mode),
    }


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def make_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    prefix = "results_qemu_smoke" if args.smoke else "results_qemu"
    return Path(f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")


def run() -> int:
    args = parse_args()
    try:
        arches = parse_arch_list(args.arch)
        datasets = ["SMOKE"] if args.smoke else parse_dataset_list(args.datasets)
        index_types = ["hnsw"] if args.smoke else parse_index_list(args.index_types)
        modes = ["vector"] if args.smoke else parse_modes(args.modes)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output_dir = make_output_dir(args)
    raw_dir = output_dir / "raw"
    print(f"Result directory: {output_dir}")
    rows: list[dict[str, str]] = []

    for arch in arches:
        print(f"== Precheck {arch} ==")
        check_vm_and_postgres(arch, args)

    for arch in arches:
        for mode in modes:
            if args.prepare_pgvector:
                print(f"== Prepare pgvector {arch} {mode} ==")
                prepare_pgvector(arch, mode, args)
            for dataset in datasets:
                for index_type in index_types:
                    for run_index in range(1, max(1, args.runs) + 1):
                        print(f"== {arch} {dataset} {index_type} {mode} run {run_index} ==")
                        row = run_single(arch, dataset, index_type, mode, run_index, args)
                        rows.append(row)
                        write_rows(raw_dir / f"{arch}_results_all.csv", [r for r in rows if r["arch"] == arch])
                        write_rows(output_dir / "results_all.csv", rows)

    write_rows(output_dir / "results_all.csv", rows)
    print("Summary:")
    for row in rows:
        print(
            f"{row['arch']} {row['dataset']} {row['index_type']} {row['mode']} "
            f"run={row['run_index']} time={row['execution_time']}s rows={row['row_count']}"
        )
    print(f"Results written to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
