#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-command orchestration for Chapter 3 physical-machine experiments.

This script runs on the local machine.  It syncs the physical-machine scripts
to the remote host, starts or attaches to the remote Chapter 3 SIFT run,
waits for completion, aggregates the result tables, validates expected
artifacts, and pulls the complete result directory back.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import os
import re
import shlex
import subprocess
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REMOTE_DIR = "/home/qtt/worksapces/lab1"
DEFAULT_SSH_HOST = "milkv-3"
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
REQUIRED_SCRIPTS = [
    "run_chapter3_physical_sift.sh",
    "aggregate_chapter3_physical.py",
    "index_build_test.py",
    "search_test.py",
    "sql_templates.py",
    "setup_pg_cgroup.sh",
]
REQUIRED_ARTIFACTS = [
    "表3-3_索引构建热点.csv",
    "表3-4_vector_l2_squared_distance指令热点.csv",
    "表3-5_索引查询热点与QPS.csv",
    "第三章物理机汇总.csv",
    "第三章物理机结果_manifest.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run, aggregate, validate, and collect Chapter 3 physical-machine experiment results.",
    )
    parser.add_argument("--ssh-host", default=DEFAULT_SSH_HOST, help="SSH config alias for the physical host")
    parser.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR, help="Remote lab1 directory")
    parser.add_argument("--local-result-root", default=str(SCRIPT_DIR / "results_physical"))
    parser.add_argument("--run-name", default="", help="Remote result directory name")
    parser.add_argument("--action", default="chapter3_all", help="Remote runner ACTION")
    parser.add_argument("--execution-time", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--query-runs", type=int, default=5)
    parser.add_argument("--index-runs", type=int, default=5)
    parser.add_argument("--hnsw-concurrency", type=int, default=1)
    parser.add_argument("--ivfflat-concurrency", type=int, default=1)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--force-new", action="store_true", help="Start a new run even if a previous run exists")
    parser.add_argument("--no-sync", action="store_true", help="Do not sync scripts before running")
    parser.add_argument("--no-wait", action="store_true", help="Start or attach and exit immediately")
    parser.add_argument("--skip-pull", action="store_true", help="Do not copy results back after validation")
    return parser.parse_args()


def log(message: str) -> None:
    print(message, flush=True)


def run_local(
    cmd: list[str],
    *,
    capture: bool = False,
    check: bool = True,
    display: str = "",
) -> subprocess.CompletedProcess[str]:
    printable = " ".join(shlex.quote(part) for part in cmd)
    log(f"[local] {display or printable}")
    completed = subprocess.run(
        cmd,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )
    if check and completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {printable}")
    return completed


def run_remote(
    args: argparse.Namespace,
    script: str,
    *,
    capture: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    encoded = base64.b64encode(script.encode("utf-8")).decode("ascii")
    remote = f"printf %s {shlex.quote(encoded)} | base64 -d | bash"
    return run_local(
        ["ssh", args.ssh_host, remote],
        capture=capture,
        check=check,
        display=f"ssh {args.ssh_host} <remote bash script>",
    )


def q(value: str | os.PathLike[str]) -> str:
    return shlex.quote(str(value))


def validate_run_name(run_name: str) -> str:
    if not RUN_NAME_RE.fullmatch(run_name):
        raise ValueError(
            "Invalid run name. Use only letters, numbers, dot, underscore, and hyphen; "
            "the first character must be alphanumeric."
        )
    return run_name


def sync_scripts(args: argparse.Namespace) -> None:
    local_files: list[str] = []
    for name in REQUIRED_SCRIPTS:
        path = SCRIPT_DIR / name
        if not path.exists():
            raise FileNotFoundError(path)
        local_files.append(str(path))

    log(f"[sync] scripts -> {args.ssh_host}:{args.remote_dir}")
    run_remote(args, f"mkdir -p {q(args.remote_dir)}")
    run_local(["scp", *local_files, f"{args.ssh_host}:{args.remote_dir}/"])

    sql_dir = SCRIPT_DIR / "sql"
    if sql_dir.exists():
        log("[sync] sql directory")
        run_local(["scp", "-r", str(sql_dir), f"{args.ssh_host}:{args.remote_dir}/"])

    run_remote(
        args,
        f"cd {q(args.remote_dir)} && chmod +x run_chapter3_physical_sift.sh setup_pg_cgroup.sh",
    )


def remote_check(args: argparse.Namespace) -> None:
    log("[check] remote physical experiment environment")
    run_remote(args, f"cd {q(args.remote_dir)} && ACTION=check ./run_chapter3_physical_sift.sh")


def get_last_run_name(args: argparse.Namespace) -> str:
    completed = run_remote(
        args,
        f"if cd {q(args.remote_dir)} 2>/dev/null; then cat last_chapter3_result_dir.txt 2>/dev/null || true; fi",
        capture=True,
        check=False,
    )
    for line in (completed.stdout or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def remote_run_dir_exists(args: argparse.Namespace, run_name: str) -> bool:
    script = f"""
cd {q(args.remote_dir)} 2>/dev/null || exit 0
if [ -d {q(run_name)} ]; then
  echo yes
else
  echo no
fi
"""
    completed = run_remote(args, script, capture=True, check=False)
    return "yes" in (completed.stdout or "").splitlines()


def any_remote_experiment_active(args: argparse.Namespace) -> bool:
    script = f"""
cd {q(args.remote_dir)} 2>/dev/null || exit 0
if ps -eo pid,ppid,etime,cmd | grep -E 'run_chapter3_physical_sift|index_build_test|search_test|perf record' | grep -v grep >/dev/null 2>&1; then
  echo running
else
  echo stopped
fi
"""
    completed = run_remote(args, script, capture=True, check=False)
    return "running" in (completed.stdout or "")


def is_remote_run_active(args: argparse.Namespace, run_name: str) -> bool:
    script = f"""
cd {q(args.remote_dir)} 2>/dev/null || exit 0
if [ -f {q(run_name + ".exit_code")} ]; then
  echo stopped
  exit 0
fi
if [ -f {q(run_name + ".pid")} ]; then
  pid=$(cat {q(run_name + ".pid")} 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    echo running
    exit 0
  fi
fi
if pgrep -af {q(run_name)} | grep -E 'run_chapter3_physical_sift|index_build_test|search_test|perf record' >/dev/null 2>&1; then
  echo running
elif ps -eo pid,ppid,etime,cmd | grep -E 'run_chapter3_physical_sift|index_build_test|search_test|perf record' | grep -v grep >/dev/null 2>&1; then
  echo running
else
  echo stopped
fi
"""
    completed = run_remote(args, script, capture=True, check=False)
    return "running" in (completed.stdout or "")


def start_remote_run(args: argparse.Namespace, run_name: str) -> None:
    remote_result = f"{args.remote_dir.rstrip('/')}/{run_name}"
    script = f"""
set -e
cd {q(args.remote_dir)}
echo {q(run_name)} > last_chapter3_result_dir.txt
rm -f {q(run_name + ".exit_code")}
export ACTION={q(args.action)}
export RESULT_ROOT={q(remote_result)}
export EXECUTION_TIME={q(args.execution_time)}
export TOP_K={q(args.top_k)}
export QUERY_RUNS={q(args.query_runs)}
export INDEX_RUNS={q(args.index_runs)}
export HNSW_CONCURRENCY={q(args.hnsw_concurrency)}
export IVFFLAT_CONCURRENCY={q(args.ivfflat_concurrency)}
export RUN_EXIT_CODE_FILE={q(run_name + ".exit_code")}
nohup bash -c 'set +e; ./run_chapter3_physical_sift.sh; rc=$?; echo "$rc" > "$RUN_EXIT_CODE_FILE"; exit "$rc"' > {q(run_name + ".runner.log")} 2>&1 < /dev/null &
echo $! > {q(run_name + ".pid")}
echo RUN_NAME={q(run_name)}
echo REMOTE_RESULT={q(remote_result)}
echo PID=$(cat {q(run_name + ".pid")})
"""
    log(f"[start] remote run: {run_name}")
    run_remote(args, script)


def show_remote_status(args: argparse.Namespace, run_name: str) -> tuple[bool, str]:
    script = f"""
cd {q(args.remote_dir)} 2>/dev/null || exit 0
running=0
has_exit_code=0
if [ -f {q(run_name + ".exit_code")} ]; then
  has_exit_code=1
  running=0
elif [ -f {q(run_name + ".pid")} ]; then
  pid=$(cat {q(run_name + ".pid")} 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then running=1; fi
fi
if [ "$has_exit_code" = "0" ] && [ "$running" = "0" ] && pgrep -af {q(run_name)} | grep -E 'run_chapter3_physical_sift|index_build_test|search_test|perf record' >/dev/null 2>&1; then
  running=1
fi
if [ "$has_exit_code" = "0" ] && [ "$running" = "0" ] && ps -eo pid,ppid,etime,cmd | grep -E 'run_chapter3_physical_sift|index_build_test|search_test|perf record' | grep -v grep >/dev/null 2>&1; then
  running=1
fi
echo RUNNING=$running
echo RUN_NAME={q(run_name)}
echo REMOTE_RESULT={q(args.remote_dir.rstrip('/') + '/' + run_name)}
if [ -f {q(run_name + ".exit_code")} ]; then
  echo EXIT_CODE=$(cat {q(run_name + ".exit_code")} 2>/dev/null || true)
fi
if [ -d {q(run_name)} ]; then
  echo TOTAL_FILES=$(find {q(run_name)} -type f 2>/dev/null | wc -l)
  echo CSV_FILES=$(find {q(run_name)} -type f -name '*.csv' 2>/dev/null | wc -l)
  echo PERF_DATA_FILES=$(find {q(run_name)} -type f -name '*.data' 2>/dev/null | wc -l)
  echo PERF_REPORT_FILES=$(find {q(run_name)} -type f \\( -name '*.report' -o -name '*.report.txt' \\) 2>/dev/null | wc -l)
fi
echo "--- active processes ---"
ps -eo pid,ppid,etime,cmd | grep -E {q(run_name + "|run_chapter3_physical_sift|index_build_test|search_test|perf record")} | grep -v grep || true
echo "--- index progress ---"
/home/qtt/worksapces/pg/pgBuild_ch3/bin/psql -U qtt -p 5433 -d lab3 -Atc "SELECT coalesce(phase,'') || ' blocks=' || blocks_done || '/' || blocks_total || ' tuples=' || tuples_done || '/' || tuples_total FROM pg_stat_progress_create_index;" 2>/dev/null || true
echo "--- log tail ---"
tail -n 30 {q(run_name + ".runner.log")} 2>/dev/null || true
"""
    completed = run_remote(args, script, capture=True, check=False)
    output = completed.stdout or ""
    return "RUNNING=1" in output, output


def wait_remote_run(args: argparse.Namespace, run_name: str) -> None:
    while True:
        running, output = show_remote_status(args, run_name)
        print(output, end="" if output.endswith("\n") else "\n", flush=True)
        if not running:
            return
        log(f"[wait] sleeping {args.poll_seconds}s before next status check")
        time.sleep(args.poll_seconds)


def aggregate_remote_run(args: argparse.Namespace, run_name: str) -> None:
    log("[aggregate] remote Chapter 3 physical CSV artifacts")
    script = f"""
set -e
cd {q(args.remote_dir)}
python3 aggregate_chapter3_physical.py --input {q(run_name)} --output-dir {q(run_name)} | tee {q(run_name + ".aggregate.log")}
"""
    run_remote(args, script)


def check_remote_exit_code(args: argparse.Namespace, run_name: str) -> None:
    if any_remote_experiment_active(args):
        raise RuntimeError(
            "Remote physical experiment is still running; refuse to aggregate or validate partial results."
        )

    script = f"""
cd {q(args.remote_dir)}
if [ -f {q(run_name + ".exit_code")} ]; then
  rc=$(cat {q(run_name + ".exit_code")} 2>/dev/null || echo 1)
  echo "REMOTE_EXIT_CODE=$rc"
  exit "$rc"
fi
echo "REMOTE_EXIT_CODE=unknown"
echo "No exit-code file exists for this run; continuing with artifact validation."
"""
    run_remote(args, script)


def validate_remote_run(args: argparse.Namespace, run_name: str) -> None:
    log("[validate] required Chapter 3 physical artifacts")
    artifact_list = repr(REQUIRED_ARTIFACTS)
    script = """
cd __REMOTE_DIR__
python3 - __RUN_NAME__ <<'PY'
import csv
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
required = __REQUIRED_ARTIFACTS__
errors = []

def normalize_index(value):
    text = (value or "").upper().replace("-", "_")
    if "IVFFLAT" in text or "IVF_FLAT" in text:
        return "IVF_FLAT"
    if "HNSW" in text:
        return "HNSW"
    return text

def rows_for(name):
    path = run_dir / name
    if not path.exists() or path.stat().st_size == 0:
        errors.append("MISSING:" + str(path))
        return []
    print("OK:" + str(path))
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

tables = {name: rows_for(name) for name in required}

build_rows = tables.get("表3-3_索引构建热点.csv", [])
build_indexes = {normalize_index(row.get("index_type", "")) for row in build_rows}
if not {"HNSW", "IVF_FLAT"}.issubset(build_indexes):
    errors.append("TABLE3-3 missing index types: " + ",".join(sorted({"HNSW", "IVF_FLAT"} - build_indexes)))

annotate_rows = tables.get("表3-4_vector_l2_squared_distance指令热点.csv", [])
if not annotate_rows:
    errors.append("TABLE3-4 has no instruction hotspot rows")
else:
    annotate_indexes = {normalize_index(row.get("index_type", "")) for row in annotate_rows}
    if not annotate_indexes:
        errors.append("TABLE3-4 has no index_type evidence")

query_rows = tables.get("表3-5_索引查询热点与QPS.csv", [])
query_indexes = {normalize_index(row.get("index_type", "")) for row in query_rows}
if not {"HNSW", "IVF_FLAT"}.issubset(query_indexes):
    errors.append("TABLE3-5 missing index types: " + ",".join(sorted({"HNSW", "IVF_FLAT"} - query_indexes)))
for index_type in ("HNSW", "IVF_FLAT"):
    qps_values = [
        row.get("qps_normal", "")
        for row in query_rows
        if normalize_index(row.get("index_type", "")) == index_type
    ]
    if not any(value not in ("", "0", "0.0", "0.000") for value in qps_values):
        errors.append("TABLE3-5 missing nonzero normal QPS for " + index_type)

perf_data_count = len(list(run_dir.rglob("*.data")))
perf_report_count = len([
    path for path in run_dir.rglob("*")
    if path.is_file() and (path.name.endswith(".report") or path.name.endswith(".report.txt"))
])
csv_count = len(list(run_dir.rglob("*.csv")))
print("PERF_DATA_COUNT=" + str(perf_data_count))
print("PERF_REPORT_COUNT=" + str(perf_report_count))
print("CSV_COUNT=" + str(csv_count))
if perf_data_count < 4:
    errors.append("Expected at least 4 perf .data files for full physical run")
if perf_report_count < 2:
    errors.append("Expected at least 2 perf report files for full physical run")

if errors:
    for error in errors:
        print(error)
    raise SystemExit(1)
PY
"""
    script = script.replace("__REMOTE_DIR__", q(args.remote_dir))
    script = script.replace("__RUN_NAME__", q(run_name))
    script = script.replace("__REQUIRED_ARTIFACTS__", artifact_list)
    run_remote(args, script)


def pull_remote_run(args: argparse.Namespace, run_name: str) -> None:
    local_root = Path(args.local_result_root).resolve()
    local_root.mkdir(parents=True, exist_ok=True)
    local_path = local_root / run_name
    if local_path.exists():
        suffix = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        local_path = local_root / f"{run_name}_pulled_{suffix}"

    log(f"[pull] remote results -> {local_path}")
    run_local(["scp", "-r", f"{args.ssh_host}:{args.remote_dir.rstrip('/')}/{run_name}", str(local_path)])
    run_local(["scp", f"{args.ssh_host}:{args.remote_dir.rstrip('/')}/{run_name}.runner.log", str(local_path)])
    run_local(["scp", f"{args.ssh_host}:{args.remote_dir.rstrip('/')}/{run_name}.aggregate.log", str(local_path)])
    log(f"LOCAL_RESULT={local_path}")


def main() -> int:
    args = parse_args()

    run_name = args.run_name.strip()
    attaching_existing = False

    if not run_name:
        last = get_last_run_name(args)
        if last and not args.force_new and is_remote_run_active(args, last):
            run_name = validate_run_name(last)
            attaching_existing = True
            log(f"[attach] existing remote run detected: {run_name}")
        else:
            run_name = validate_run_name("chapter3_physical_sift_full_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    else:
        run_name = validate_run_name(run_name)
        attaching_existing = is_remote_run_active(args, run_name) and not args.force_new

    if not args.no_sync:
        if attaching_existing:
            log("[sync] skip script sync because an existing remote run is active")
        else:
            if any_remote_experiment_active(args):
                raise RuntimeError(
                    "A physical experiment process is already active on the remote host. "
                    "Refuse to sync or start a new run because it could change scripts used by the running job."
                )
            sync_scripts(args)

    remote_check(args)

    if is_remote_run_active(args, run_name) and not args.force_new:
        log(f"[attach] continue monitoring remote run: {run_name}")
    else:
        if any_remote_experiment_active(args):
            raise RuntimeError(
                "Another physical experiment process is active on the remote host. "
                "Do not start a new full run while perf/QPS collection is running."
            )
        if is_remote_run_active(args, run_name):
            raise RuntimeError(f"Remote run {run_name} is already active; omit --force-new to attach.")
        if remote_run_dir_exists(args, run_name):
            raise RuntimeError(f"Remote result directory already exists: {run_name}. Use a new --run-name.")
        start_remote_run(args, run_name)

    if args.no_wait:
        log("[nowait] remote run started or attached")
        log(f"RUN_NAME={run_name}")
        return 0

    wait_remote_run(args, run_name)
    check_remote_exit_code(args, run_name)
    aggregate_remote_run(args, run_name)
    validate_remote_run(args, run_name)

    if not args.skip_pull:
        pull_remote_run(args, run_name)

    log(f"[done] Chapter 3 physical experiment workflow completed: {run_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
