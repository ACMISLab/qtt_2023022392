from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from demo_common import (
    CASES_DIR,
    MODEL_REGISTRY,
    RESULTS_DIR,
    command_text,
    ensure_dir,
    load_model_registry,
    load_demo_env,
    parse_key_value_line,
    read_text,
    rel,
    run_command,
    safe_name,
    split_csv_list,
    timestamp,
    write_csv,
    write_json,
    write_text,
)


TARGET_BEGIN = "// DEMO_TARGET_BEGIN"
TARGET_END = "// DEMO_TARGET_END"
RVV_INTRINSIC_RE = re.compile(r"\b__riscv_[A-Za-z0-9_]+\b")
CODE_FENCE_RE = re.compile(r"```(?:c|C)?\s*(.*?)```", re.DOTALL)
FUNCTION_NAME_RE = re.compile(r"\b(?:float|double|int|void)\s+(target_[A-Za-z0-9_]+)\s*\(")

FIELDNAMES = [
    "timestamp",
    "case",
    "model_id",
    "model_label",
    "resolved_model",
    "resolved_base_url",
    "prompt_file",
    "response_file",
    "candidate_file",
    "compile_log",
    "run_log",
    "used_intrinsics",
    "compile_pass",
    "semantic_pass",
    "rvv_pass",
    "status",
    "ref_ns",
    "opt_ns",
    "speedup",
    "checksum_ref",
    "checksum_opt",
    "max_abs_error",
    "error_message",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run standalone fine-tuning demo cases with one-shot LLM prompts.")
    parser.add_argument("--case", default="weighted_l2_clip", help="Case name, comma list, or all.")
    parser.add_argument("--models", default="base7b,rvv_coder", help="Model ids, comma list, or all.")
    parser.add_argument("--registry", type=Path, default=MODEL_REGISTRY)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Write prompts and commands without calling LLM or Milk-V.")
    parser.add_argument("--remote-host", default=os.environ.get("MILKV_HOST", "root@172.19.101.29"))
    parser.add_argument("--remote-dir", default=os.environ.get("MILKV_DEMO_DIR", "/home/qtt/worksapces/lab2/demo_runs"))
    parser.add_argument("--ssh-key", default=os.environ.get("MILKV_SSH_KEY", r"C:/Users/30747/.ssh/id_rsa_milkv"))
    parser.add_argument("--remote-timeout", type=int, default=240)
    parser.add_argument("--keep-going", action="store_true", help="Continue after a per-case failure.")
    return parser


def available_cases() -> list[str]:
    return sorted(path.stem for path in CASES_DIR.glob("*.c"))


def select_cases(selection: str) -> list[str]:
    known = available_cases()
    items = split_csv_list(selection)
    if not items or items == ["all"]:
        return known
    unknown = [item for item in items if item not in known]
    if unknown:
        raise ValueError(f"unknown case(s): {', '.join(unknown)}; available: {', '.join(known)}")
    return items


def select_models(selection: str, registry: dict[str, dict[str, Any]]) -> list[str]:
    items = split_csv_list(selection)
    if not items or items == ["all"]:
        return list(registry.keys())
    unknown = [item for item in items if item not in registry]
    if unknown:
        raise ValueError(f"unknown model(s): {', '.join(unknown)}; available: {', '.join(registry)}")
    return items


def target_block(source: str) -> tuple[str, str]:
    start = source.index(TARGET_BEGIN) + len(TARGET_BEGIN)
    end = source.index(TARGET_END)
    block = source[start:end].strip()
    match = FUNCTION_NAME_RE.search(block)
    if not match:
        raise ValueError("target function marker block does not contain a target_* function")
    return match.group(1), block


def replace_target_block(source: str, optimized_code: str) -> str:
    start = source.index(TARGET_BEGIN) + len(TARGET_BEGIN)
    end = source.index(TARGET_END)
    return source[:start] + "\n" + optimized_code.strip() + "\n" + source[end:]


def extract_code(response_text: str) -> str:
    match = CODE_FENCE_RE.search(response_text)
    if match:
        return match.group(1).strip()
    return response_text.strip()


def build_prompt(case_name: str, source: str) -> str:
    function_name, target = target_block(source)
    return f"""You are an expert RISC-V RVV C optimizer.

Task: rewrite exactly one function, `{function_name}`, using RVV 1.0 intrinsics.

Hard requirements:
1. Preserve the exact function signature and return type.
2. Preserve the scalar semantics of the reference implementation in the same file.
3. Use real non-trivial `__riscv_*` intrinsics, not only `__riscv_vsetvl_*`.
4. Keep tail handling correct for any `n`.
5. Do not output `main`, test code, explanations, or markdown outside one C code block.
6. It is acceptable to include small local helper code only if it is required by `{function_name}`.

Compile target:
`gcc -O3 -march=rv64gcv_zvfh -mabi=lp64d -std=c11 <file>.c -lm`

Current target function:
```c
{target}
```

Full standalone test file for context:
```c
{source}
```

Return only the optimized `{function_name}` implementation in one C code block.
"""


def api_key_for_model(model_id: str, config: dict[str, Any]) -> str:
    env_name = str(config.get("api_key_env") or "").strip()
    key = os.environ.get(env_name, "") if env_name else ""
    if key:
        return key
    if config.get("allow_dummy_key"):
        return "rvv-local-key"
    raise RuntimeError(f"model {model_id} requires environment variable {env_name}")


def preflight_api_keys(model_ids: list[str], registry: dict[str, dict[str, Any]], *, dry_run: bool) -> None:
    if dry_run:
        return
    for model_id in model_ids:
        api_key_for_model(model_id, registry[model_id])


def invoke_chat_model(prompt: str, model_id: str, config: dict[str, Any]) -> str:
    if config.get("api_format") != "chat_completions":
        raise ValueError(f"unsupported api_format for demo: {config.get('api_format')}")
    url = str(config["base_url"]).rstrip("/") + "/chat/completions"
    payload = {
        "model": config["model"],
        "messages": [
            {
                "role": "system",
                "content": "You generate correct, compilable RISC-V RVV C functions and no extra prose.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": float(config.get("temperature", 0.1)),
        "max_tokens": int(config.get("max_tokens", 4096)),
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key_for_model(model_id, config)}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=int(config.get("timeout_seconds", 180))) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    payload = json.loads(body)
    try:
        return payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"unexpected LLM response shape: {body[:1000]}") from exc


def ssh_prefix(ssh_key: str) -> list[str]:
    command = ["ssh", "-o", "StrictHostKeyChecking=accept-new"]
    key_path = Path(ssh_key)
    if ssh_key and key_path.exists():
        command.extend(["-i", ssh_key])
    return command


def scp_prefix(ssh_key: str) -> list[str]:
    command = ["scp", "-o", "StrictHostKeyChecking=accept-new"]
    key_path = Path(ssh_key)
    if ssh_key and key_path.exists():
        command.extend(["-i", ssh_key])
    return command


def remote_compile_commands(args: argparse.Namespace, run_id: str, case_name: str, model_id: str, source_name: str) -> dict[str, list[str]]:
    remote_case_dir = f"{args.remote_dir.rstrip('/')}/{safe_name(run_id)}_{safe_name(case_name)}_{safe_name(model_id)}"
    remote_source = f"{remote_case_dir}/{source_name}"
    mkdir_cmd = [*ssh_prefix(args.ssh_key), args.remote_host, f"mkdir -p {shlex.quote(remote_case_dir)}"]
    scp_cmd = [*scp_prefix(args.ssh_key), source_name, f"{args.remote_host}:{remote_source}"]
    compile_shell = (
        f"cd {shlex.quote(remote_case_dir)} && "
        f"gcc -O3 -march=rv64gcv_zvfh -mabi=lp64d -std=c11 {shlex.quote(source_name)} -lm -o demo.out"
    )
    run_shell = f"cd {shlex.quote(remote_case_dir)} && ./demo.out"
    compile_cmd = [*ssh_prefix(args.ssh_key), args.remote_host, compile_shell]
    run_cmd = [*ssh_prefix(args.ssh_key), args.remote_host, run_shell]
    return {
        "mkdir": mkdir_cmd,
        "scp": scp_cmd,
        "compile": compile_cmd,
        "run": run_cmd,
    }


def parse_demo_output(stdout: str) -> dict[str, str]:
    for line in stdout.splitlines():
        if line.startswith("DEMO_RESULT "):
            return parse_key_value_line(line)
    return {}


def compile_and_run_remote(
    args: argparse.Namespace,
    run_id: str,
    case_name: str,
    model_id: str,
    candidate_path: Path,
    case_dir: Path,
) -> dict[str, Any]:
    source_name = candidate_path.name
    commands = remote_compile_commands(args, run_id, case_name, model_id, source_name)
    write_text(case_dir / "remote_commands.txt", "\n".join(f"{name}: {command_text(cmd)}" for name, cmd in commands.items()) + "\n")

    mkdir_result = run_command(commands["mkdir"], timeout=args.remote_timeout)
    if mkdir_result.returncode != 0:
        return {
            "compile_pass": False,
            "semantic_pass": False,
            "error_message": "remote mkdir failed: " + (mkdir_result.stderr or mkdir_result.stdout),
        }

    scp_result = run_command(commands["scp"], cwd=case_dir, timeout=args.remote_timeout)
    if scp_result.returncode != 0:
        return {
            "compile_pass": False,
            "semantic_pass": False,
            "error_message": "scp failed: " + (scp_result.stderr or scp_result.stdout),
        }

    compile_result = run_command(commands["compile"], timeout=args.remote_timeout)
    write_text(case_dir / "compile.log", compile_result.stdout + compile_result.stderr)
    if compile_result.returncode != 0:
        return {
            "compile_pass": False,
            "semantic_pass": False,
            "compile_log": case_dir / "compile.log",
            "error_message": "remote compile failed",
        }

    run_result = run_command(commands["run"], timeout=args.remote_timeout)
    write_text(case_dir / "run.log", run_result.stdout + run_result.stderr)
    parsed = parse_demo_output(run_result.stdout)
    semantic_pass = run_result.returncode == 0 and parsed.get("status") == "pass"
    return {
        "compile_pass": True,
        "semantic_pass": semantic_pass,
        "compile_log": case_dir / "compile.log",
        "run_log": case_dir / "run.log",
        "status": parsed.get("status", "run_failed" if run_result.returncode else "unknown"),
        "ref_ns": parsed.get("ref_ns", ""),
        "opt_ns": parsed.get("opt_ns", ""),
        "speedup": parsed.get("speedup", ""),
        "checksum_ref": parsed.get("checksum_ref", ""),
        "checksum_opt": parsed.get("checksum_opt", ""),
        "max_abs_error": parsed.get("max_abs_error", ""),
        "error_message": "" if semantic_pass else (run_result.stderr or run_result.stdout or "semantic validation failed"),
    }


def run_one(
    args: argparse.Namespace,
    run_id: str,
    run_dir: Path,
    case_name: str,
    model_id: str,
    model_config: dict[str, Any],
) -> dict[str, Any]:
    case_source = CASES_DIR / f"{case_name}.c"
    source = read_text(case_source)
    function_name, _ = target_block(source)
    prompt = build_prompt(case_name, source)
    case_dir = ensure_dir(run_dir / case_name / model_id)
    prompt_path = case_dir / "prompt.txt"
    write_text(prompt_path, prompt)

    row: dict[str, Any] = {
        "timestamp": timestamp(),
        "case": case_name,
        "model_id": model_id,
        "model_label": model_config.get("label", model_id),
        "resolved_model": model_config.get("model", ""),
        "resolved_base_url": model_config.get("base_url", ""),
        "prompt_file": rel(prompt_path),
        "response_file": "",
        "candidate_file": "",
        "compile_log": "",
        "run_log": "",
        "used_intrinsics": "",
        "compile_pass": False,
        "semantic_pass": False,
        "rvv_pass": False,
        "status": "dry_run" if args.dry_run else "not_run",
        "error_message": "",
    }

    if args.dry_run:
        commands = remote_compile_commands(args, run_id, case_name, model_id, f"{case_name}_{model_id}.c")
        write_text(case_dir / "dry_run_commands.txt", "\n".join(f"{name}: {command_text(cmd)}" for name, cmd in commands.items()) + "\n")
        return row

    response_text = invoke_chat_model(prompt, model_id, model_config)
    response_path = case_dir / "response.txt"
    write_text(response_path, response_text)
    optimized_code = extract_code(response_text)
    if function_name not in optimized_code:
        raise RuntimeError(f"LLM response does not contain required function {function_name}")

    optimized_path = case_dir / "optimized_function.c"
    write_text(optimized_path, optimized_code)
    used_intrinsics = sorted(set(RVV_INTRINSIC_RE.findall(optimized_code)))
    rvv_pass = any(item != "__riscv_vsetvl" and not item.startswith("__riscv_vsetvl_") for item in used_intrinsics)
    candidate_source = replace_target_block(source, optimized_code)
    candidate_path = case_dir / f"{case_name}_{model_id}.c"
    write_text(candidate_path, candidate_source)

    row.update(
        {
            "response_file": rel(response_path),
            "candidate_file": rel(candidate_path),
            "used_intrinsics": ";".join(used_intrinsics),
            "rvv_pass": rvv_pass,
        }
    )
    result = compile_and_run_remote(args, run_id, case_name, model_id, candidate_path, case_dir)
    row.update(result)
    row["compile_log"] = rel(result["compile_log"]) if result.get("compile_log") else ""
    row["run_log"] = rel(result["run_log"]) if result.get("run_log") else ""
    return row


def print_summary(rows: list[dict[str, Any]], csv_path: Path) -> None:
    run_dir = csv_path.parent
    print("")
    print("Fine-tune demo result")
    print("=" * 72)
    print(f"Run directory : {rel(run_dir)}")
    print(f"Summary CSV   : {rel(csv_path)}")
    print("")

    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row.get("case") or ""), []).append(row)

    for case_name, case_rows in by_case.items():
        print(f"Case: {case_name}")
        print_table(
            ["model", "compile", "semantic", "rvv", "status", "speedup", "note"],
            [
                [
                    row.get("model_id", ""),
                    state_text(row, "compile_pass"),
                    state_text(row, "semantic_pass"),
                    state_text(row, "rvv_pass"),
                    row.get("status", ""),
                    speedup_text(row.get("speedup", "")),
                    short_text(row.get("error_message", "")),
                ]
                for row in case_rows
            ],
        )
        print("")

    print("Artifacts")
    print("-" * 72)
    for row in rows:
        label = f"{row.get('case', '')}/{row.get('model_id', '')}"
        print(f"[{label}]")
        for name, field in [
            ("prompt", "prompt_file"),
            ("response", "response_file"),
            ("candidate", "candidate_file"),
            ("compile_log", "compile_log"),
            ("run_log", "run_log"),
        ]:
            value = row.get(field, "")
            if value:
                print(f"  {name:<11}: {value}")
        if row.get("error_message"):
            print(f"  error      : {short_text(row.get('error_message', ''), limit=160)}")
    print("")


def print_table(headers: list[str], rows: list[list[Any]]) -> None:
    text_rows = [[str(item) for item in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in text_rows:
        for index, item in enumerate(row):
            widths[index] = max(widths[index], len(item))
    print("| " + " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)) + " |")
    print("| " + " | ".join("-" * widths[index] for index in range(len(headers))) + " |")
    for row in text_rows:
        print("| " + " | ".join(item.ljust(widths[index]) for index, item in enumerate(row)) + " |")


def pass_text(value: Any) -> str:
    if value is True or str(value).lower() == "true":
        return "PASS"
    if value is False or str(value).lower() == "false":
        return "FAIL"
    return "-"


def state_text(row: dict[str, Any], field: str) -> str:
    status = str(row.get("status") or "")
    if status == "dry_run":
        return "SKIP"
    if field == "semantic_pass" and not bool_value(row.get("compile_pass")):
        return "SKIP"
    return pass_text(row.get(field))


def bool_value(value: Any) -> bool:
    return value is True or str(value).lower() == "true"


def speedup_text(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "-"
    try:
        return f"{float(text):.6f}x"
    except ValueError:
        return text


def short_text(value: Any, *, limit: int = 80) -> str:
    text = " ".join(str(value or "").split())
    if not text:
        return "-"
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def main() -> int:
    args = build_parser().parse_args()
    load_demo_env()
    registry = load_model_registry(args.registry)
    case_names = select_cases(args.case)
    model_ids = select_models(args.models, registry)
    preflight_api_keys(model_ids, registry, dry_run=args.dry_run)

    run_id = "finetune_demo_" + timestamp()
    run_dir = ensure_dir(args.results_dir / run_id)
    write_json(
        run_dir / "run_config.json",
        {
            "run_id": run_id,
            "cases": case_names,
            "models": model_ids,
            "dry_run": args.dry_run,
            "remote_host": args.remote_host,
            "remote_dir": args.remote_dir,
            "registry": rel(args.registry),
        },
    )

    rows: list[dict[str, Any]] = []
    failures = 0
    for case_name in case_names:
        for model_id in model_ids:
            try:
                row = run_one(args, run_id, run_dir, case_name, model_id, registry[model_id])
            except Exception as exc:
                failures += 1
                case_dir = ensure_dir(run_dir / case_name / model_id)
                write_text(case_dir / "error.txt", str(exc) + "\n")
                row = {
                    "timestamp": timestamp(),
                    "case": case_name,
                    "model_id": model_id,
                    "model_label": registry[model_id].get("label", model_id),
                    "resolved_model": registry[model_id].get("model", ""),
                    "resolved_base_url": registry[model_id].get("base_url", ""),
                    "status": "error",
                    "compile_pass": False,
                    "semantic_pass": False,
                    "rvv_pass": False,
                    "error_message": str(exc),
                }
                if not args.keep_going:
                    rows.append(row)
                    csv_path = run_dir / "summary.csv"
                    write_csv(csv_path, rows, FIELDNAMES)
                    print_summary(rows, csv_path)
                    return 1
            rows.append(row)

    csv_path = run_dir / "summary.csv"
    write_csv(csv_path, rows, FIELDNAMES)
    print_summary(rows, csv_path)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
