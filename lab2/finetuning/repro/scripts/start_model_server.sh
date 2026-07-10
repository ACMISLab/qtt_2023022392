#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
PID_DIR="${QWEN_PID_DIR:-${ROOT_DIR}/outputs/eval/server/pids}"
LOG_DIR="${QWEN_LOG_DIR:-${ROOT_DIR}/outputs/eval/server/logs}"
RUN_DIR="${QWEN_RUN_DIR:-${ROOT_DIR}/outputs/eval/server/runtime}"
HEALTH_CHECK_TIMEOUT_S="${QWEN_SERVER_HEALTH_TIMEOUT_S:-900}"
HEALTH_CHECK_INTERVAL_S="${QWEN_SERVER_HEALTH_INTERVAL_S:-2}"

SERVER_NAME="${QWEN_SERVER_NAME:-qwen}"
HOST="${QWEN_SERVER_HOST:-127.0.0.1}"
PORT="${QWEN_SERVER_PORT:-8000}"
DTYPE="${QWEN_SERVER_DTYPE:-bfloat16}"
VISIBLE_DEVICES="${QWEN_CUDA_VISIBLE_DEVICES:-0}"
MAX_MODEL_LEN="${QWEN_MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${QWEN_MAX_NUM_SEQS:-12}"
MAX_NUM_BATCHED_TOKENS="${QWEN_MAX_NUM_BATCHED_TOKENS:-0}"
GPU_MEMORY_UTILIZATION="${QWEN_GPU_MEMORY_UTILIZATION:-0.8}"
SERVED_MODEL_NAME="${QWEN_SERVED_MODEL_NAME:-Qwen2.5-Coder-7B-Instruct}"
API_SERVER_MODULE="${QWEN_API_SERVER_MODULE:-vllm.entrypoints.openai.api_server}"
TORCH_ALLOC_CONF="${QWEN_TORCH_ALLOC_CONF:-expandable_segments:True}"

have_command() {
  local candidate="$1"
  if [[ "${candidate}" == */* ]]; then
    [[ -x "${candidate}" ]]
    return
  fi
  command -v "${candidate}" >/dev/null 2>&1
}

if ! have_command "${PYTHON_BIN}"; then
  echo "python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ -z "${QWEN_MODEL_PATH:-}" ]]; then
  echo "QWEN_MODEL_PATH is required" >&2
  exit 1
fi
if [[ ! -e "${QWEN_MODEL_PATH}" ]]; then
  echo "model path not found: ${QWEN_MODEL_PATH}" >&2
  exit 1
fi
if ! "${PYTHON_BIN}" -c "import vllm" >/dev/null 2>&1; then
  echo "missing python module: vllm" >&2
  exit 1
fi

resolve_model_path() {
  "${PYTHON_BIN}" - "${QWEN_MODEL_PATH}" <<'PY'
import os
import sys

print(os.path.abspath(sys.argv[1]))
PY
}

QWEN_MODEL_PATH="$(resolve_model_path)"

resolve_max_model_len() {
  if [[ -n "${QWEN_MAX_MODEL_LEN:-}" ]]; then
    echo "${QWEN_MAX_MODEL_LEN}"
    return 0
  fi

  local config_path="${QWEN_MODEL_PATH}/config.json"
  if [[ -f "${config_path}" ]]; then
    "${PYTHON_BIN}" - "${config_path}" <<'PY'
import json
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
try:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
except Exception:
    print("8192")
    raise SystemExit(0)

value = payload.get("max_position_embeddings")
if isinstance(value, int) and value > 0:
    print(value)
else:
    print("8192")
PY
    return 0
  fi

  echo "8192"
}

MAX_MODEL_LEN="$(resolve_max_model_len)"

mkdir -p "${PID_DIR}" "${LOG_DIR}" "${RUN_DIR}"

pid_file="${PID_DIR}/${SERVER_NAME}.pid"
log_file="${LOG_DIR}/${SERVER_NAME}.log"
work_dir="${RUN_DIR}/${SERVER_NAME}"

if [[ -f "${pid_file}" ]]; then
  existing_pid="$(cat "${pid_file}")"
  if kill -0 "${existing_pid}" 2>/dev/null; then
    existing_stat="$(ps -o stat= -p "${existing_pid}" 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ -n "${existing_stat}" && "${existing_stat}" != Z* ]]; then
      echo "${SERVER_NAME} already running on pid ${existing_pid}"
      exit 0
    fi
  fi
  rm -f "${pid_file}"
fi

mkdir -p "${work_dir}"
(
  cd "${work_dir}"
  export CUDA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
  export TOKENIZERS_PARALLELISM=false
  export PYTORCH_CUDA_ALLOC_CONF="${TORCH_ALLOC_CONF}"
  command=(
    "${PYTHON_BIN}"
    -m
    "${API_SERVER_MODULE}"
    --model
    "${QWEN_MODEL_PATH}"
    --served-model-name
    "${SERVED_MODEL_NAME}"
    --host
    "${HOST}"
    --port
    "${PORT}"
    --dtype
    "${DTYPE}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --max-model-len "${MAX_MODEL_LEN}"
  )
  if [[ "${MAX_NUM_BATCHED_TOKENS}" != "0" ]]; then
    command+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
  fi
  if command -v setsid >/dev/null 2>&1; then
    setsid "${command[@]}" </dev/null >"${log_file}" 2>&1 &
  else
    nohup "${command[@]}" </dev/null >"${log_file}" 2>&1 &
  fi
  echo $! > "${pid_file}"
)

pid="$(cat "${pid_file}")"
echo "starting ${SERVER_NAME} on ${HOST}:${PORT} pid ${pid} visible_devices=${VISIBLE_DEVICES} max_num_seqs=${MAX_NUM_SEQS} max_model_len=${MAX_MODEL_LEN} gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"

elapsed=0
until curl -fsS "http://${HOST}:${PORT}/health" >/dev/null 2>&1; do
  if ! kill -0 "${pid}" 2>/dev/null; then
    echo "${SERVER_NAME} exited before becoming healthy; see ${log_file}" >&2
    rm -f "${pid_file}"
    exit 1
  fi
  if (( elapsed >= HEALTH_CHECK_TIMEOUT_S )); then
    echo "${SERVER_NAME} did not become healthy within ${HEALTH_CHECK_TIMEOUT_S}s; see ${log_file}" >&2
    exit 1
  fi
  sleep "${HEALTH_CHECK_INTERVAL_S}"
  ((elapsed += HEALTH_CHECK_INTERVAL_S))
done

echo "started ${SERVER_NAME} on ${HOST}:${PORT} pid ${pid} visible_devices=${VISIBLE_DEVICES} max_num_seqs=${MAX_NUM_SEQS} max_model_len=${MAX_MODEL_LEN} gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
