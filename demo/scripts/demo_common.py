from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
DEMO_DIR = SCRIPT_DIR.parent
REPO_ROOT = DEMO_DIR.parent
RESULTS_DIR = DEMO_DIR / "results"
CASES_DIR = DEMO_DIR / "finetune_cases"
MODEL_REGISTRY = DEMO_DIR / "model_registry.json"
DEMO_ENV_FILE = DEMO_DIR / ".env"

FINETUNE_CONFIG = REPO_ROOT / "lab2" / "finetuning" / "repro" / "configs" / "train_plus_api_20260403_fullrepro.json"
FINETUNE_RUN_SUMMARY = (
    REPO_ROOT
    / "lab2"
    / "finetuning"
    / "models"
    / "rvv_sft_plus_api_20260403_fullrepro"
    / "metrics"
    / "run_summary.json"
)
FINETUNE_TRAIN_METRICS = (
    REPO_ROOT
    / "lab2"
    / "finetuning"
    / "models"
    / "rvv_sft_plus_api_20260403_fullrepro"
    / "metrics"
    / "train_metrics.json"
)


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_demo_env(path: Path = DEMO_ENV_FILE, *, override: bool = False) -> list[str]:
    """Load key=value pairs from demo/.env without printing secret values."""
    loaded: list[str] = []
    if not path.exists():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_model_registry(path: Path = MODEL_REGISTRY) -> dict[str, dict[str, Any]]:
    payload = read_json(path)
    models = payload.get("models", {})
    if not isinstance(models, dict) or not models:
        raise ValueError(f"no models found in {path}")
    rvv = models.get("rvv_coder")
    if isinstance(rvv, dict):
        env_overrides = {
            "model": "RVVCODER_MODEL",
            "base_url": "RVVCODER_BASE_URL",
            "api_format": "RVVCODER_API_FORMAT",
            "api_key_env": "RVVCODER_API_KEY_ENV",
            "temperature": "RVVCODER_TEMPERATURE",
            "max_tokens": "RVVCODER_MAX_TOKENS",
            "timeout_seconds": "RVVCODER_TIMEOUT_SECONDS",
        }
        for field, env_name in env_overrides.items():
            if os.environ.get(env_name):
                value: Any = os.environ[env_name]
                if field in {"temperature"}:
                    value = float(value)
                elif field in {"max_tokens", "timeout_seconds"}:
                    value = int(value)
                rvv[field] = value
    return models


def split_csv_list(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        values = [value]
    else:
        values = list(value)
    result: list[str] = []
    for raw in values:
        for part in str(raw or "").split(","):
            item = part.strip()
            if item:
                result.append(item)
    return list(dict.fromkeys(result))


def command_text(command: Sequence[str]) -> str:
    return subprocess.list2cmdline([str(item) for item in command])


def run_command(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    child_env = os.environ.copy() if env is None else env.copy()
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    child_env.setdefault("PYTHONUTF8", "1")
    return subprocess.run(
        [str(item) for item in command],
        cwd=str(cwd) if cwd else None,
        env=child_env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def parse_key_value_line(line: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for token in line.strip().split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        result[key] = value
    return result


def find_latest_dir(parent: Path, prefix: str) -> Path | None:
    if not parent.exists():
        return None
    candidates = [path for path in parent.iterdir() if path.is_dir() and path.name.startswith(prefix)]
    return max(candidates, key=lambda path: path.stat().st_mtime, default=None)


def rel(path: Path | str) -> str:
    candidate = Path(path)
    try:
        return str(candidate.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "item"


def require_files(paths: Iterable[Path]) -> list[str]:
    missing = [str(path) for path in paths if not path.exists()]
    return missing


def python_executable() -> str:
    return sys.executable or "python"


def merged_env_with_repo_pythonpath() -> dict[str, str]:
    env = os.environ.copy()
    current = env.get("PYTHONPATH", "")
    paths = [str(REPO_ROOT)]
    if current:
        paths.append(current)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env
