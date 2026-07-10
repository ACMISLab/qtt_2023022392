from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from demo_common import REPO_ROOT, RESULTS_DIR, command_text, ensure_dir, load_demo_env, python_executable, read_csv, rel, run_command, timestamp, write_json, write_text


TSVC_KERNEL = "s3113"
VECTOR_FUNCTION = "HalfvecL2SquaredDistanceDefault"
FUNCTION_REPORT_NAME = "lab2_function_comparison.md"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Lab2 live demo subset through existing lab2 scripts.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--target-speedup", type=float, default=1.2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--concurrency", type=int, default=1)
    return parser


def lab2_paths() -> dict[str, Path]:
    lab2 = REPO_ROOT / "lab2"
    project_root = lab2 / "project" / "rvv_vectorization_assistant"
    return {
        "lab2": lab2,
        "project_root": project_root,
        "exp1_script": lab2 / "scripts" / "run_exp1_tsvc52.py",
        "exp3_script": lab2 / "scripts" / "run_exp3_vector53.py",
        "tsvc_source": project_root / "TSVC_2" / "nonvec" / f"{TSVC_KERNEL}.c",
        "vector_source": project_root / "vector_functions" / "basic_compute_functions.c",
    }


def command_plan(args: argparse.Namespace, run_dir: Path) -> list[dict[str, Any]]:
    paths = lab2_paths()
    exp1_csv = run_dir / "lab2_tsvc_s3113.csv"
    exp3_csv = run_dir / "lab2_vector53_HalfvecL2SquaredDistanceDefault.csv"
    common = [
        "--results-dir",
        str(run_dir),
        "--max-iterations",
        str(args.max_iterations),
        "--target-speedup",
        str(args.target_speedup),
        "--concurrency",
        str(args.concurrency),
        "--limit",
        "0",
    ]
    return [
        {
            "name": "lab2_exp1_tsvc_s3113",
            "csv": exp1_csv,
            "command": [
                python_executable(),
                str(paths["exp1_script"]),
                *common,
                "--tsvc-kernel",
                TSVC_KERNEL,
                "--output-csv",
                str(exp1_csv),
            ],
        },
        {
            "name": "lab2_exp3_vector53_halfvec_l2",
            "csv": exp3_csv,
            "command": [
                python_executable(),
                str(paths["exp3_script"]),
                *common,
                "--vector-function",
                VECTOR_FUNCTION,
                "--output-csv",
                str(exp3_csv),
            ],
        },
    ]


def preflight() -> None:
    paths = lab2_paths()
    missing = [str(path) for path in paths.values() if isinstance(path, Path) and not path.exists()]
    if missing:
        raise FileNotFoundError("missing required Lab2 demo files: " + ", ".join(missing))
    source_text = paths["vector_source"].read_text(encoding="utf-8")
    if VECTOR_FUNCTION not in source_text:
        raise ValueError(f"{VECTOR_FUNCTION} not found in {paths['vector_source']}")


def summarize_csv(csv_path: Path) -> dict[str, Any]:
    rows = read_csv(csv_path)
    if not rows:
        return {"rows": 0}
    row = rows[-1]
    return {
        "rows": len(rows),
        "function": row.get("function", ""),
        "success": row.get("success", ""),
        "checksum_match": row.get("checksum_match", ""),
        "speedup": row.get("speedup", ""),
        "iteration_count": row.get("iteration_count", ""),
        "error_message": row.get("error_message", ""),
    }


def format_bool(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"true", "1", "yes"}:
        return "yes"
    if text in {"false", "0", "no"}:
        return "no"
    return str(value or "-")


def format_speedup(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "-"
    try:
        return f"{float(text):.2f}x"
    except ValueError:
        return text


def result_title(name: str, summary: dict[str, Any]) -> str:
    function = str(summary.get("function") or "").strip()
    if name == "lab2_exp1_tsvc_s3113":
        return f"Exp1 TSVC52 / {function or TSVC_KERNEL}"
    if name == "lab2_exp3_vector53_halfvec_l2":
        return f"Exp3 Vector53 / {function or VECTOR_FUNCTION}"
    return function or name


def manifest_path_value(value: Any) -> Path:
    path = Path(str(value or ""))
    return path if path.is_absolute() else REPO_ROOT / path


def table_value(value: Any) -> str:
    text = str(value or "-").replace("\n", " ").strip()
    return text.replace("|", "\\|") or "-"


def fenced_code(code: str, language: str = "c") -> str:
    body = str(code or "").rstrip()
    if not body:
        body = "/* not recorded */"
    fence = "```"
    while fence in body:
        fence += "`"
    return f"{fence}{language}\n{body}\n{fence}\n"


def latest_csv_row(csv_path: Path) -> dict[str, str]:
    rows = read_csv(csv_path)
    return rows[-1] if rows else {}


def write_function_report(run_dir: Path, manifest: dict[str, Any]) -> Path | None:
    if manifest.get("dry_run") or not manifest.get("results"):
        return None

    command_by_name = {entry["name"]: entry for entry in manifest["commands"]}
    lines: list[str] = [
        "# Lab2 Demo Function Comparison",
        "",
        f"- Run: `{manifest.get('run_id', '-')}`",
        f"- Results directory: `{rel(run_dir)}`",
        f"- Commands: `{rel(run_dir / 'commands.txt')}`",
        "",
    ]

    for result in manifest["results"]:
        name = str(result.get("name") or "")
        csv_path = manifest_path_value(result.get("csv"))
        row = latest_csv_row(csv_path)
        summary = result.get("summary", {})
        merged_summary = {**summary, **row}
        command_entry = command_by_name.get(name, {})

        lines += [
            f"## {result_title(name, merged_summary)}",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Success | {table_value(format_bool(merged_summary.get('success')))} |",
            f"| Checksum match | {table_value(format_bool(merged_summary.get('checksum_match')))} |",
            f"| Speedup | {table_value(format_speedup(merged_summary.get('speedup')))} |",
            f"| Iterations | {table_value(merged_summary.get('iteration_count'))} |",
            f"| CSV | `{table_value(result.get('csv'))}` |",
            f"| Log | `{table_value(command_entry.get('log'))}` |",
            "",
            "### Original Function",
            "",
            fenced_code(row.get("original_function_code", "")),
            "### Optimized Function",
            "",
            fenced_code(row.get("optimized_function_code", "")),
        ]

        error_message = str(merged_summary.get("error_message") or "").strip()
        if error_message:
            lines += ["### Error", "", error_message, ""]

    report_path = run_dir / FUNCTION_REPORT_NAME
    write_text(report_path, "\n".join(lines).rstrip() + "\n")
    return report_path


def print_run_report(
    run_dir: Path,
    manifest: dict[str, Any],
    *,
    commands_path: Path,
    manifest_path: Path,
) -> None:
    command_by_name = {entry["name"]: entry for entry in manifest["commands"]}
    title = "Lab2 demo dry run" if manifest.get("dry_run") else "Lab2 demo complete"

    print()
    print(title)
    print(f"Run dir : {rel(run_dir)}")
    print(f"Manifest: {rel(manifest_path)}")
    print(f"Commands: {rel(commands_path)}")
    if manifest.get("function_report"):
        print(f"Functions: {manifest['function_report']}")

    if manifest.get("dry_run"):
        print()
        print("Planned commands were written to commands.txt.")
        return

    print()
    print("Results:")
    for result in manifest["results"]:
        name = result["name"]
        summary = result.get("summary", {})
        command_entry = command_by_name.get(name, {})
        print(f"- {result_title(name, summary)}")
        print(
            "  "
            f"success={format_bool(summary.get('success'))}  "
            f"checksum={format_bool(summary.get('checksum_match'))}  "
            f"speedup={format_speedup(summary.get('speedup'))}  "
            f"iterations={summary.get('iteration_count') or '-'}"
        )
        print(f"  csv: {result.get('csv', '-')}")
        print(f"  log: {command_entry.get('log', '-')}")
        error_message = str(summary.get("error_message") or "").strip()
        if error_message:
            print(f"  error: {error_message}")


def main() -> int:
    args = build_parser().parse_args()
    load_demo_env()
    preflight()
    run_id = "lab2_demo_" + timestamp()
    run_dir = ensure_dir(args.results_dir / run_id)
    plan = command_plan(args, run_dir)
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "dry_run": args.dry_run,
        "tsvc_kernel": TSVC_KERNEL,
        "vector_function": VECTOR_FUNCTION,
        "commands": [],
        "results": [],
    }

    for item in plan:
        command = item["command"]
        log_path = run_dir / f"{item['name']}.log"
        manifest["commands"].append(
            {
                "name": item["name"],
                "command": command_text(command),
                "csv": rel(item["csv"]),
                "log": rel(log_path),
            }
        )
        if args.dry_run:
            continue
        result = run_command(command, cwd=REPO_ROOT / "lab2", timeout=None)
        write_text(log_path, result.stdout + result.stderr)
        manifest["results"].append(
            {
                "name": item["name"],
                "returncode": result.returncode,
                "csv": rel(item["csv"]),
                "summary": summarize_csv(item["csv"]),
            }
        )
        if result.returncode != 0:
            manifest_path = run_dir / "lab2_demo_manifest.json"
            commands_path = run_dir / "commands.txt"
            function_report_path = write_function_report(run_dir, manifest)
            if function_report_path:
                manifest["function_report"] = rel(function_report_path)
            write_json(manifest_path, manifest)
            write_text(commands_path, "\n".join(entry["command"] for entry in manifest["commands"]) + "\n")
            print_run_report(run_dir, manifest, commands_path=commands_path, manifest_path=manifest_path)
            print()
            print(f"Failed: {item['name']} rc={result.returncode} log={rel(log_path)}")
            return result.returncode

    manifest_path = run_dir / "lab2_demo_manifest.json"
    commands_path = run_dir / "commands.txt"
    function_report_path = write_function_report(run_dir, manifest)
    if function_report_path:
        manifest["function_report"] = rel(function_report_path)
    write_json(manifest_path, manifest)
    write_text(commands_path, "\n".join(entry["command"] for entry in manifest["commands"]) + "\n")
    print_run_report(run_dir, manifest, commands_path=commands_path, manifest_path=manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
