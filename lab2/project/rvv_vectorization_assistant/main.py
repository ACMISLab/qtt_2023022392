#!/usr/bin/env python
"""
RVV Vectorization Assistant single entrypoint.

Only this script should be used as a CLI entrypoint.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import os
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Any, Dict, List


APP_VERSION = "1.0.0"


def _load_env_file() -> None:
    """Load .env entries into process env without overriding existing values."""
    candidate_paths = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
    ]

    seen_paths = set()
    for env_path in candidate_paths:
        resolved = env_path.resolve()
        if resolved in seen_paths or not env_path.exists():
            continue
        seen_paths.add(resolved)

        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue

        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue

            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ.setdefault(key, value)


def setup_logging(verbose: bool = False) -> Path:
    level = logging.DEBUG if verbose else logging.INFO
    log_dir = Path(os.environ.get("RVV_LOG_DIR", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    log_path = log_dir / f"session_{run_id}.log"
    os.environ["RVV_MAIN_LOG_PATH"] = str(log_path)

    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root.addHandler(console_handler)
    root.addHandler(file_handler)

    logging.getLogger(__name__).info("session log file: %s", log_path)
    return log_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RVV Vectorization Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --source tests/e2e_test_source.c --function VectorL2SquaredDistance --results-csv results/runs.csv\n"
            "  python main.py --config tests/e2e_test_config.json --results-csv results/runs.csv --max-iterations 6 --target-speedup 1.2\n"
            "  python main.py --suite tsvc --function s111 --results-csv results/runs.csv --disable-performance-test --disable-vecopt-kb --disable-rvv-kb\n"
            "  python main.py --suite pgvector --function VectorL2SquaredDistance --results-csv results/runs.csv --enable-performance-test --disable-analysis --disable-vecopt-kb --disable-rvv-kb\n"
            "  python main.py --source tests/e2e_test_source.c --function VectorL2SquaredDistance --results-csv results/runs.csv --disable-analysis --disable-performance-test\n"
            "  python main.py --health-check\n"
        ),
    )

    parser.add_argument("-c", "--config", type=str, help="Pipeline JSON config path")
    parser.add_argument("-s", "--source", type=str, help="C source file path")
    parser.add_argument("-f", "--function", type=str, help="Function name")
    parser.add_argument(
        "--suite",
        type=str,
        choices=["tsvc", "pgvector"],
        default=None,
        help="Function-name-only mode: provide only --function, system resolves source/harness from suite.",
    )
    parser.add_argument("--init-func", type=str, help="Init function code string")
    parser.add_argument("--checksum-func", type=str, help="Checksum function code string")
    parser.add_argument("--test-harness", type=str, help="Path to test harness .c/.txt file")

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Override max iterations for iterative optimization",
    )
    parser.add_argument(
        "--target-speedup",
        type=float,
        default=None,
        help="Override target speedup for iterative optimization",
    )

    # Model preset (single name -> base_url/api_key/model/api_format/default params)
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model preset name (see docs/model_configs.md). Sets llm.base_url/api_key/model/api_format in-memory.",
    )

    # LLM overrides (in-memory only; does not modify YAML on disk)
    parser.add_argument("--llm-model", type=str, default=None, help="Override llm.model")
    parser.add_argument("--llm-base-url", type=str, default=None, help="Override llm.base_url")
    parser.add_argument("--llm-timeout", type=int, default=None, help="Override llm.timeout (seconds)")
    parser.add_argument("--llm-max-retries", type=int, default=None, help="Override llm.max_retries")
    parser.add_argument("--llm-temperature", type=float, default=None, help="Override llm.temperature and llm.generation.temperature")
    parser.add_argument("--llm-max-tokens", type=int, default=None, help="Override llm.max_tokens and llm.generation.max_tokens")
    parser.add_argument("--llm-top-p", type=float, default=None, help="Override llm.top_p and llm.generation.top_p")

    # Feature toggles (tri-state): if omitted, keep YAML defaults
    analysis_group = parser.add_mutually_exclusive_group()
    analysis_group.set_defaults(enable_analysis=None)
    analysis_group.add_argument("--enable-analysis", dest="enable_analysis", action="store_const", const=True, help="Enable vectorization analysis stage")
    analysis_group.add_argument("--disable-analysis", dest="enable_analysis", action="store_const", const=False, help="Disable vectorization analysis stage (skip compile/assembly/report)")

    perf_group = parser.add_mutually_exclusive_group()
    perf_group.set_defaults(enable_performance_test=None)
    perf_group.add_argument("--enable-performance-test", dest="enable_performance_test", action="store_const", const=True, help="Enable performance validation")
    perf_group.add_argument("--disable-performance-test", dest="enable_performance_test", action="store_const", const=False, help="Disable performance validation (no speedup measurement / perf iteration)")

    vecopt_group = parser.add_mutually_exclusive_group()
    vecopt_group.set_defaults(enable_vecopt_kb=None)
    vecopt_group.add_argument("--enable-vecopt-kb", dest="enable_vecopt_kb", action="store_const", const=True, help="Enable vectorization optimization knowledge base (vec_opt)")
    vecopt_group.add_argument("--disable-vecopt-kb", dest="enable_vecopt_kb", action="store_const", const=False, help="Disable vectorization optimization knowledge base (vec_opt)")

    rvv_group = parser.add_mutually_exclusive_group()
    rvv_group.set_defaults(enable_rvv_kb=None)
    rvv_group.add_argument("--enable-rvv-kb", dest="enable_rvv_kb", action="store_const", const=True, help="Enable RVV intrinsics knowledge base hints/allowlist")
    rvv_group.add_argument("--disable-rvv-kb", dest="enable_rvv_kb", action="store_const", const=False, help="Disable RVV intrinsics knowledge base hints/allowlist")

    parser.add_argument(
        "--results-csv",
        type=str,
        default=None,
        help="Append run summary to this .csv file (required for pipeline runs)",
    )
    parser.add_argument("-o", "--output", type=str, help="Override result output directory")
    parser.add_argument("--app-config", type=str, default="config/config.yaml", help="YAML app config path")
    parser.add_argument("--show-code", action="store_true", help="Print optimized code when available")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")

    parser.add_argument("--health-check", action="store_true", help="Check runtime dependencies")
    parser.add_argument("--version", action="store_true", help="Print version")
    return parser.parse_args()


def _read_text_if_file(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"file not found: {p}")
    return p.read_text(encoding="utf-8")


_RESULTS_CSV_FIELDS: List[str] = [
    "timestamp",
    "execution_id",
    "mode",
    "suite",
    "function",
    "app_config",
    "config_json",
    "source_file",
    "results_json",
    "log_file",
    "enable_analysis",
    "enable_performance_test",
    "enable_vecopt_kb",
    "enable_rvv_kb",
    "max_iterations",
    "target_speedup",
    "llm_model",
    "llm_base_url",
    "llm_timeout",
    "llm_max_retries",
    "llm_temperature",
    "llm_max_tokens",
    "llm_top_p",
    "success",
    "final_stage",
    "checksum_match",
    "speedup",
    "perf_gcc_original_time_ns",
    "perf_clang_original_time_ns",
    "perf_gcc_optimized_time_ns",
    "perf_clang_optimized_time_ns",
    "perf_not_met",
    "iteration_count",
    "total_execution_time",
    "error_message",
    "original_function_code",
    "optimized_function_code",
    "run_config_json",
]


def _nested_get(d: Any, keys: List[str], default=None):
    cur = d
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _extract_execution_id_from_result(result) -> Optional[str]:
    try:
        for line in (result.execution_log or []):
            m = re.search(r"\bID:\s*([A-Za-z0-9_\\-]+)\b", str(line))
            if m:
                return m.group(1)
    except Exception:
        return None
    return None


def _extract_function_only(code: Optional[str], function_name: str) -> str:
    if not code:
        return ""
    try:
        from shared.semantic_contracts import extract_function_text

        fn = extract_function_text(code, function_name)
        return fn.strip() if fn else str(code).strip()
    except Exception:
        return str(code).strip()


def _append_results_csv(results_csv: Path, row: Dict[str, Any]) -> None:
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    if results_csv.suffix.lower() != ".csv":
        raise ValueError(f"--results-csv must be a .csv file: {results_csv}")

    file_exists = results_csv.exists()
    with results_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_RESULTS_CSV_FIELDS, extrasaction="ignore", quoting=csv.QUOTE_MINIMAL)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in _RESULTS_CSV_FIELDS})


def _write_run_summary_csv(
    *,
    results_csv_path: str,
    mode: str,
    args: argparse.Namespace,
    orchestrator,
    result,
    source_file: Optional[Path],
) -> None:
    results_csv = Path(results_csv_path)
    cfg_data = {}
    try:
        cfg_data = getattr(orchestrator, "config_manager", None).config_data or {}
    except Exception:
        cfg_data = {}

    function_name = getattr(args, "function", None) or ""
    if not function_name and getattr(args, "config", None):
        try:
            cfg_json = Path(str(args.config))
            if cfg_json.exists():
                payload = json.loads(cfg_json.read_text(encoding="utf-8"))
                function_name = str(payload.get("function_name") or payload.get("function") or "").strip()
        except Exception:
            function_name = function_name or ""
    execution_id = _extract_execution_id_from_result(result) or ""
    results_json = ""
    try:
        if execution_id:
            results_dir = getattr(orchestrator, "results_directory", Path("vectorization_results"))
            results_json = str(Path(results_dir) / f"{execution_id}_result.json")
    except Exception:
        results_json = ""

    llm_cfg = _nested_get(cfg_data, ["llm"], {}) or {}
    vec_cfg = _nested_get(cfg_data, ["vectorization"], {}) or {}
    kb_cfg = _nested_get(cfg_data, ["knowledge"], {}) or {}

    perf_gcc_original_time_ns = 0
    perf_gcc_optimized_time_ns = 0
    perf_clang_original_time_ns = 0
    perf_clang_optimized_time_ns = 0
    try:
        stage_results = getattr(result, "stage_results", None) or {}
        for stage_key, stage_result in stage_results.items():
            stage_name = getattr(stage_key, "value", None) or str(stage_key)
            data = getattr(stage_result, "data", None) or {}
            if stage_name == "validation":
                perf_gcc_original_time_ns = int(data.get("perf_gcc_original_time_ns") or 0)
                perf_gcc_optimized_time_ns = int(data.get("perf_gcc_optimized_time_ns") or 0)
                perf_clang_original_time_ns = int(data.get("perf_clang_original_time_ns") or 0)
                perf_clang_optimized_time_ns = int(data.get("perf_clang_optimized_time_ns") or 0)
    except Exception:
        pass

    effective = {
        "mode": mode,
        "suite": getattr(args, "suite", None),
        "function": function_name,
        "app_config": getattr(args, "app_config", None),
        "config_json": getattr(args, "config", None),
        "source": getattr(args, "source", None),
        "output": getattr(args, "output", None),
        "pipeline": getattr(getattr(orchestrator, "config", None), "to_dict", lambda: {})(),
        "vectorization": {
            "enable_analysis": vec_cfg.get("enable_analysis"),
            "enable_performance_test": vec_cfg.get("enable_performance_test"),
            "require_rvv_intrinsics": vec_cfg.get("require_rvv_intrinsics"),
        },
        "knowledge": {
            "vec_opt": {"enabled": _nested_get(kb_cfg, ["vec_opt", "enabled"], None)},
            "rvv_intrinsics": {"enabled": _nested_get(kb_cfg, ["rvv_intrinsics", "enabled"], None)},
        },
        "llm": {
            "model": llm_cfg.get("model"),
            "base_url": llm_cfg.get("base_url"),
            "timeout": llm_cfg.get("timeout"),
            "max_retries": llm_cfg.get("max_retries"),
            "temperature": llm_cfg.get("temperature"),
            "max_tokens": llm_cfg.get("max_tokens"),
            "top_p": llm_cfg.get("top_p"),
        },
        "remote_execution": _nested_get(cfg_data, ["remote_execution"], {}) or {},
        "env": {
            "RVV_REQUIRE_RVV_INTRINSICS": os.environ.get("RVV_REQUIRE_RVV_INTRINSICS"),
        },
    }

    row: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "execution_id": execution_id,
        "mode": mode,
        "suite": getattr(args, "suite", "") or "",
        "function": function_name,
        "app_config": getattr(args, "app_config", "") or "",
        "config_json": getattr(args, "config", "") or "",
        "source_file": str(source_file) if source_file is not None else (getattr(args, "source", "") or ""),
        "results_json": results_json,
        "log_file": os.environ.get("RVV_MAIN_LOG_PATH", ""),
        "enable_analysis": vec_cfg.get("enable_analysis", ""),
        "enable_performance_test": vec_cfg.get("enable_performance_test", ""),
        "enable_vecopt_kb": _nested_get(kb_cfg, ["vec_opt", "enabled"], ""),
        "enable_rvv_kb": _nested_get(kb_cfg, ["rvv_intrinsics", "enabled"], ""),
        "max_iterations": getattr(getattr(orchestrator, "config", None), "max_iterations", ""),
        "target_speedup": getattr(getattr(orchestrator, "config", None), "target_speedup", ""),
        "llm_model": llm_cfg.get("model", ""),
        "llm_base_url": llm_cfg.get("base_url", ""),
        "llm_timeout": llm_cfg.get("timeout", ""),
        "llm_max_retries": llm_cfg.get("max_retries", ""),
        "llm_temperature": llm_cfg.get("temperature", ""),
        "llm_max_tokens": llm_cfg.get("max_tokens", ""),
        "llm_top_p": llm_cfg.get("top_p", ""),
        "success": getattr(result, "success", ""),
        "final_stage": getattr(getattr(result, "final_stage", None), "value", "") or "",
        "checksum_match": getattr(result, "checksum_match", ""),
        "speedup": getattr(result, "speedup", ""),
        "perf_gcc_original_time_ns": perf_gcc_original_time_ns,
        "perf_clang_original_time_ns": perf_clang_original_time_ns,
        "perf_gcc_optimized_time_ns": perf_gcc_optimized_time_ns,
        "perf_clang_optimized_time_ns": perf_clang_optimized_time_ns,
        "perf_not_met": getattr(result, "perf_not_met", ""),
        "iteration_count": getattr(result, "iteration_count", ""),
        "total_execution_time": getattr(result, "total_execution_time", ""),
        "error_message": getattr(result, "error_message", "") or "",
        "original_function_code": _extract_function_only(getattr(result, "original_code", ""), function_name),
        "optimized_function_code": _extract_function_only(getattr(result, "optimized_code", ""), function_name),
        "run_config_json": json.dumps(effective, ensure_ascii=False, sort_keys=True),
    }

    _append_results_csv(results_csv, row)


def _set_nested_config_value(config_data: dict, path: str, value) -> None:
    keys = [k for k in (path or "").split(".") if k]
    if not keys:
        return
    cur = config_data
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur[keys[-1]] = value


def _apply_cli_overrides_to_config(config_manager, args: argparse.Namespace) -> None:
    cfg = getattr(config_manager, "config_data", None)
    if not isinstance(cfg, dict):
        return

    # Model preset (applied first, then explicit --llm-* overrides can refine)
    if getattr(args, "model", None):
        try:
            from llm.model_presets import resolve_model_preset

            preset = resolve_model_preset(str(args.model))
            _set_nested_config_value(cfg, "llm.base_url", preset.base_url)
            _set_nested_config_value(cfg, "llm.model", preset.model)
            _set_nested_config_value(cfg, "llm.api_format", preset.api_format)
            api_key = os.environ.get(preset.api_key_env)
            _set_nested_config_value(
                cfg,
                "llm.api_key",
                api_key if api_key is not None else f"__MISSING_ENV_VAR_{preset.api_key_env}__",
            )

            defaults = preset.default_params or {}
            if "timeout" in defaults:
                _set_nested_config_value(cfg, "llm.timeout", int(defaults["timeout"]))
            if "temperature" in defaults:
                _set_nested_config_value(cfg, "llm.temperature", float(defaults["temperature"]))
                _set_nested_config_value(cfg, "llm.generation.temperature", float(defaults["temperature"]))
            if "max_tokens" in defaults:
                _set_nested_config_value(cfg, "llm.max_tokens", int(defaults["max_tokens"]))
                _set_nested_config_value(cfg, "llm.generation.max_tokens", int(defaults["max_tokens"]))
            if "reasoning_effort" in defaults:
                _set_nested_config_value(cfg, "llm.generation.reasoning_effort", str(defaults["reasoning_effort"]))
        except Exception:
            # Surface as later configuration error; keep main override logic side-effect free on failure.
            pass

    # LLM overrides
    if getattr(args, "llm_model", None) is not None:
        _set_nested_config_value(cfg, "llm.model", args.llm_model)
    if getattr(args, "llm_base_url", None) is not None:
        _set_nested_config_value(cfg, "llm.base_url", args.llm_base_url)
    if getattr(args, "llm_timeout", None) is not None:
        _set_nested_config_value(cfg, "llm.timeout", int(args.llm_timeout))
    if getattr(args, "llm_max_retries", None) is not None:
        _set_nested_config_value(cfg, "llm.max_retries", int(args.llm_max_retries))

    if getattr(args, "llm_temperature", None) is not None:
        _set_nested_config_value(cfg, "llm.temperature", float(args.llm_temperature))
        _set_nested_config_value(cfg, "llm.generation.temperature", float(args.llm_temperature))
    if getattr(args, "llm_max_tokens", None) is not None:
        _set_nested_config_value(cfg, "llm.max_tokens", int(args.llm_max_tokens))
        _set_nested_config_value(cfg, "llm.generation.max_tokens", int(args.llm_max_tokens))
    if getattr(args, "llm_top_p", None) is not None:
        _set_nested_config_value(cfg, "llm.top_p", float(args.llm_top_p))
        _set_nested_config_value(cfg, "llm.generation.top_p", float(args.llm_top_p))

    # Feature toggles
    if getattr(args, "enable_analysis", None) is not None:
        _set_nested_config_value(cfg, "vectorization.enable_analysis", bool(args.enable_analysis))
    if getattr(args, "enable_performance_test", None) is not None:
        _set_nested_config_value(cfg, "vectorization.enable_performance_test", bool(args.enable_performance_test))
    if getattr(args, "enable_vecopt_kb", None) is not None:
        _set_nested_config_value(cfg, "knowledge.vec_opt.enabled", bool(args.enable_vecopt_kb))
    if getattr(args, "enable_rvv_kb", None) is not None:
        _set_nested_config_value(cfg, "knowledge.rvv_intrinsics.enabled", bool(args.enable_rvv_kb))


def _build_orchestrator(app_config_path: str, args: argparse.Namespace):
    from config.settings import ConfigManager
    from knowledge.vec_opt import VectorizationFailureAnalyzer
    from llm import LLMManager
    from orchestration import VectorizationOrchestrator
    from prompts import PromptManager
    from prompts.directory_manager import PromptsDirectoryManager

    config_manager = ConfigManager(app_config_path)
    _apply_cli_overrides_to_config(config_manager, args)
    llm_manager = LLMManager(config_manager)
    prompts_dir_manager = PromptsDirectoryManager(config_manager)
    prompt_manager = PromptManager(config_manager, prompts_dir_manager)
    knowledge_enabled = True
    try:
        knowledge_enabled = bool(
            ((config_manager.config_data or {}).get("knowledge", {}) or {})
            .get("vec_opt", {})
            .get("enabled", True)
        )
    except Exception:
        knowledge_enabled = True
    knowledge_manager = VectorizationFailureAnalyzer(config_manager, silent=True) if knowledge_enabled else None
    orchestrator = VectorizationOrchestrator(
        config_manager=config_manager,
        llm_manager=llm_manager,
        prompt_manager=prompt_manager,
        knowledge_manager=knowledge_manager,
    )
    return orchestrator, llm_manager


def _extract_pg_number_of_ones(code: str) -> str:
    m = re.search(r"(?s)\bconst\s+uint8\s+pg_number_of_ones\s*\[\s*256\s*\]\s*=\s*\{.*?\}\s*;", code or "")
    if not m:
        raise RuntimeError("pg_number_of_ones table not found in vector_functions/basic_compute_functions.c")
    return m.group(0).strip()


_C_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_C_LINE_COMMENT_RE = re.compile(r"//.*?$", re.M)
_PGVECTOR_DECL_RE = re.compile(
    r"^\s*(?:extern\s+)?(?:static\s+)?(?:inline\s+)?(?:const\s+)?(?:unsigned\s+)?(?:signed\s+)?"
    r"(?:long\s+)?(?:short\s+)?(?:void|int|float|double|char|size_t|ssize_t|half|bool|"
    r"int8|int16|int32|int64|uint8|uint16|uint32|uint64|"
    r"int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|"
    r"vfloat32m\d+_t|vint32m\d+_t|vuint32m\d+_t|vfloat64m\d+_t|vint64m\d+_t|vuint64m\d+_t|"
    r"\w+_t)\s*\*?\s*(?P<name>[A-Za-z_]\w*)\s*\([^;]*\)\s*;",
    re.M,
)
_PGVECTOR_DEF_RE = re.compile(
    r"(?m)^\s*(?:static\s+)?(?:inline\s+)?(?:extern\s+)?[A-Za-z_][\w\s\*]*\b(?P<name>[A-Za-z_]\w*)\s*\([^;]*\)\s*\{"
)


def _strip_c_comments(code: str) -> str:
    code = _C_BLOCK_COMMENT_RE.sub("", code or "")
    code = _C_LINE_COMMENT_RE.sub("", code)
    return code


def _pgvector_function_map(src: str, hdr: str) -> Dict[str, str]:
    from shared.semantic_contracts import extract_function_text

    ordered_names: List[str] = []
    seen_names = set()
    bad_names = {"if", "for", "while", "switch"}

    for match in _PGVECTOR_DEF_RE.finditer(src or ""):
        name = match.group("name")
        if not name or name in bad_names or name in seen_names:
            continue
        seen_names.add(name)
        ordered_names.append(name)

    for match in _PGVECTOR_DECL_RE.finditer(hdr or ""):
        name = match.group("name")
        if not name or name in bad_names or name in seen_names:
            continue
        seen_names.add(name)
        ordered_names.append(name)

    functions: Dict[str, str] = {}
    for name in ordered_names:
        fn_text = extract_function_text(src, name)
        if fn_text:
            functions[name] = fn_text.strip()
    return functions


def _pgvector_direct_dependencies(function_name: str, function_text: str, local_names: set[str]) -> List[str]:
    cleaned = _strip_c_comments(function_text)
    deps: List[str] = []
    seen = set()
    for callee in re.findall(r"\b([A-Za-z_]\w*)\s*\(", cleaned):
        if callee == function_name or callee not in local_names or callee in seen:
            continue
        seen.add(callee)
        deps.append(callee)
    return deps


def _collect_pgvector_function_closure(function_name: str, src: str, hdr: str) -> List[str]:
    functions = _pgvector_function_map(src, hdr)
    if function_name not in functions:
        raise RuntimeError(f"function not found in pgvector source: {function_name}")

    local_names = set(functions)
    ordered: List[str] = []
    visiting = set()
    visited = set()

    def visit(name: str) -> None:
        if name in visited:
            return
        if name in visiting:
            return
        visiting.add(name)
        for dep in _pgvector_direct_dependencies(name, functions[name], local_names):
            visit(dep)
        visiting.remove(name)
        visited.add(name)
        ordered.append(functions[name])

    visit(function_name)
    return ordered


def _analysis_tu_for_pgvector_function(function_name: str) -> str:
    repo_root = Path(__file__).resolve().parent
    src_path = repo_root / "vector_functions" / "basic_compute_functions.c"
    hdr_path = repo_root / "vector_functions" / "basic_compute_functions.h"
    src = src_path.read_text(encoding="utf-8", errors="ignore")
    hdr = hdr_path.read_text(encoding="utf-8", errors="ignore")
    function_closure = _collect_pgvector_function_closure(function_name, src, hdr)

    table = _extract_pg_number_of_ones(src)
    return (
        "/* auto-generated analysis TU (main.py) */\n"
        + hdr.strip()
        + "\n\n"
        + table
        + "\n\n"
        + "\n\n".join(function_closure)
        + "\n"
    )


def _resolve_suite_run_inputs(
    args: argparse.Namespace,
    config_manager,
) -> Tuple[Path, Optional[str], Optional[Path]]:
    """
    Returns (source_file_path, test_harness_code_or_none, temp_dir_or_none).
    """
    if not args.suite or not args.function:
        raise ValueError("suite mode requires --suite and --function")

    suite = str(args.suite).strip().lower()
    function_name = str(args.function).strip()

    if suite == "tsvc":
        src = Path("TSVC_2") / "nonvec" / f"{function_name}.c"
        if not src.exists():
            raise FileNotFoundError(f"TSVC kernel source not found: {src}")
        return src, None, None

    if suite == "pgvector":
        tu = _analysis_tu_for_pgvector_function(function_name)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"pgvector_tu_{function_name}_"))
        src = tmp_dir / f"{function_name}.c"
        src.write_text(tu, encoding="utf-8")

        try:
            from validation.test_generator import TestGenerator
            from validation.pgvector_perf_config import resolve_pgvector_perf_config
        except ImportError:
            from .validation.test_generator import TestGenerator  # type: ignore
            from .validation.pgvector_perf_config import resolve_pgvector_perf_config  # type: ignore

        perf_cfg = {}
        try:
            perf_cfg = (config_manager.get_config("validation.performance") or {}) if config_manager is not None else {}
        except Exception:
            perf_cfg = {}

        pgvector_perf = resolve_pgvector_perf_config(perf_cfg)

        tg = TestGenerator()
        harness = tg.build_pgvector_harness(
            function_name=function_name,
            original_code=tu,
            dim=pgvector_perf.dim,
            iterations=pgvector_perf.iterations,
            warmup_runs=pgvector_perf.warmup_runs,
            test_runs=pgvector_perf.test_runs,
        )
        if not harness:
            raise RuntimeError("failed to auto-generate pgvector harness")
        return src, harness, tmp_dir

    raise ValueError(f"unknown suite: {suite}")


def _apply_runtime_overrides(
    orchestrator,
    max_iterations: Optional[int],
    target_speedup: Optional[float],
    output_dir: Optional[str],
) -> None:
    executor_cfg = getattr(getattr(orchestrator, "executor", None), "config", None)

    if max_iterations is not None:
        orchestrator.config.max_iterations = max_iterations
        if isinstance(executor_cfg, dict):
            executor_cfg["max_iterations"] = max_iterations
        if getattr(orchestrator, "executor", None) is not None:
            orchestrator.executor.max_iterations = max_iterations
    if target_speedup is not None:
        orchestrator.config.target_speedup = target_speedup
        if isinstance(executor_cfg, dict):
            executor_cfg["target_speedup"] = target_speedup
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        orchestrator.results_directory = out


def _print_result_summary(result) -> None:
    print("\n=== Pipeline Result ===")
    print(f"success: {result.success}")
    print(f"final_stage: {result.final_stage.value}")
    print(f"iterations: {result.iteration_count}")
    print(f"checksum_match: {result.checksum_match}")
    print(f"speedup: {result.speedup:.6f}x")
    if result.error_message:
        print(f"error: {result.error_message}")


async def _run_pipeline_from_json_config(args: argparse.Namespace) -> int:
    logger = logging.getLogger(__name__)
    orchestrator, llm_manager = _build_orchestrator(args.app_config, args)
    try:
        _apply_runtime_overrides(
            orchestrator,
            args.max_iterations,
            args.target_speedup,
            args.output,
        )
        result = await orchestrator.run_pipeline_from_config(args.config)
        _print_result_summary(result)
        try:
            _write_run_summary_csv(
                results_csv_path=args.results_csv,
                mode="config",
                args=args,
                orchestrator=orchestrator,
                result=result,
                source_file=None,
            )
        except Exception as exc:
            logger.error("failed to append results csv: %s", exc, exc_info=True)
            return 2
        if args.show_code and result.optimized_code:
            print("\n=== Optimized Code ===\n")
            print(result.optimized_code)
        return 0 if result.success else 1
    except Exception as exc:
        logger.error("pipeline exception: %s", exc, exc_info=True)
        return 2
    finally:
        try:
            remote_manager = orchestrator.executor.compiler_manager.remote_manager
            if remote_manager:
                remote_manager.cleanup()
        except Exception:
            pass
        try:
            llm_manager.cleanup()
        except Exception:
            pass


async def _run_pipeline_from_suite(args: argparse.Namespace) -> int:
    logger = logging.getLogger(__name__)
    orchestrator, llm_manager = _build_orchestrator(args.app_config, args)
    tmp_dir: Optional[Path] = None
    try:
        source_path, harness_code, tmp_dir = _resolve_suite_run_inputs(args, orchestrator.config_manager)
        _apply_runtime_overrides(
            orchestrator,
            args.max_iterations,
            args.target_speedup,
            args.output,
        )
        result = await orchestrator.run_pipeline(
            function_name=args.function,
            source_file=source_path,
            init_func=None,
            checksum_func=None,
            test_harness=harness_code,
        )
        _print_result_summary(result)
        try:
            _write_run_summary_csv(
                results_csv_path=args.results_csv,
                mode="suite",
                args=args,
                orchestrator=orchestrator,
                result=result,
                source_file=source_path,
            )
        except Exception as exc:
            logger.error("failed to append results csv: %s", exc, exc_info=True)
            return 2
        if args.show_code and result.optimized_code:
            print("\n=== Optimized Code ===\n")
            print(result.optimized_code)
        return 0 if result.success else 1
    except Exception as exc:
        logger.error("pipeline exception: %s", exc, exc_info=True)
        return 2
    finally:
        if tmp_dir is not None:
            try:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                pass
        try:
            remote_manager = orchestrator.executor.compiler_manager.remote_manager
            if remote_manager:
                remote_manager.cleanup()
        except Exception:
            pass
        try:
            llm_manager.cleanup()
        except Exception:
            pass


async def _run_pipeline_from_args(args: argparse.Namespace) -> int:
    logger = logging.getLogger(__name__)

    source_path = Path(args.source)
    if not source_path.exists():
        logger.error("source file not found: %s", source_path)
        return 1

    if not args.function:
        logger.error("missing --function")
        return 2

    harness_code = None
    try:
        harness_code = _read_text_if_file(args.test_harness)
    except Exception as exc:
        logger.error("failed to read test harness: %s", exc)
        return 1

    orchestrator, llm_manager = _build_orchestrator(args.app_config, args)
    try:
        _apply_runtime_overrides(
            orchestrator,
            args.max_iterations,
            args.target_speedup,
            args.output,
        )
        result = await orchestrator.run_pipeline(
            function_name=args.function,
            source_file=source_path,
            init_func=args.init_func,
            checksum_func=args.checksum_func,
            test_harness=harness_code,
        )
        _print_result_summary(result)
        try:
            _write_run_summary_csv(
                results_csv_path=args.results_csv,
                mode="direct",
                args=args,
                orchestrator=orchestrator,
                result=result,
                source_file=source_path,
            )
        except Exception as exc:
            logger.error("failed to append results csv: %s", exc, exc_info=True)
            return 2
        if args.show_code and result.optimized_code:
            print("\n=== Optimized Code ===\n")
            print(result.optimized_code)
        return 0 if result.success else 1
    except Exception as exc:
        logger.error("pipeline exception: %s", exc, exc_info=True)
        return 2
    finally:
        try:
            remote_manager = orchestrator.executor.compiler_manager.remote_manager
            if remote_manager:
                remote_manager.cleanup()
        except Exception:
            pass
        try:
            llm_manager.cleanup()
        except Exception:
            pass


def health_check(app_config: str) -> int:
    print(f"RVV Vectorization Assistant v{APP_VERSION}")
    print("=" * 44)
    checks = [
        ("config", "config.settings", "ConfigManager"),
        ("llm", "llm", "LLMManager"),
        ("prompts", "prompts", "PromptManager"),
        ("orchestration", "orchestration", "VectorizationOrchestrator"),
        ("validation", "validation", "ExecutionEngine"),
        ("knowledge", "knowledge.vec_opt", "VectorizationFailureAnalyzer"),
    ]

    ok = True
    for name, mod, symbol in checks:
        try:
            m = __import__(mod, fromlist=[symbol])
            getattr(m, symbol)
            print(f"{name}: OK")
        except Exception as exc:
            ok = False
            print(f"{name}: FAIL ({exc})")

    try:
        from config.settings import ConfigManager

        cfg = ConfigManager(app_config)
        loaded = bool(cfg.get_config())
        print(f"config_file: {'OK' if loaded else 'FAIL'} ({app_config})")
        ok = ok and loaded
    except Exception as exc:
        ok = False
        print(f"config_file: FAIL ({exc})")

    print("=" * 44)
    return 0 if ok else 1


def main() -> int:
    _load_env_file()
    args = parse_args()

    if args.version:
        print(APP_VERSION)
        return 0

    setup_logging(args.verbose)

    if args.health_check:
        return health_check(args.app_config)

    if (args.config or args.source or args.suite) and not args.results_csv:
        print("error: missing required --results-csv <file.csv> for pipeline runs")
        return 2

    if args.config:
        return asyncio.run(_run_pipeline_from_json_config(args))

    if args.suite and args.function and not args.source:
        return asyncio.run(_run_pipeline_from_suite(args))

    if args.source and args.function:
        return asyncio.run(_run_pipeline_from_args(args))

    print("error: provide --config or (--source and --function)")
    print("or provide --suite and --function for function-name-only mode")
    print("use --help for usage")
    return 2


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        try:
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        except Exception:
            pass
    raise SystemExit(main())
