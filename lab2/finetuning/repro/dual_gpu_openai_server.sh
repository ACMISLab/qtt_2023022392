#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_DIR="${RVV_SERVER_PID_DIR:-${ROOT_DIR}/outputs/serve_dual_gpu/pids}"
LOG_DIR="${RVV_SERVER_LOG_DIR:-${ROOT_DIR}/outputs/serve_dual_gpu/logs}"
RUN_DIR="${RVV_SERVER_RUN_DIR:-${ROOT_DIR}/outputs/serve_dual_gpu/runtime}"

SERVER_NAME="${RVV_SERVER_NAME:-rvv_sft_final_mixed_unique_v1_20260319}"
HOST="${RVV_SERVER_HOST:-0.0.0.0}"
PORT="${RVV_SERVER_PORT:-8000}"
CUDA_DEVICES="${RVV_CUDA_VISIBLE_DEVICES:-0,1}"
TENSOR_PARALLEL_SIZE="${RVV_TENSOR_PARALLEL_SIZE:-2}"
DTYPE="${RVV_SERVER_DTYPE:-bfloat16}"
GPU_MEMORY_UTILIZATION="${RVV_GPU_MEMORY_UTILIZATION:-0.90}"
MAX_NUM_SEQS="${RVV_MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${RVV_MAX_NUM_BATCHED_TOKENS:-0}"
HEALTH_CHECK_TIMEOUT_S="${RVV_SERVER_HEALTH_TIMEOUT_S:-900}"
HEALTH_CHECK_INTERVAL_S="${RVV_SERVER_HEALTH_INTERVAL_S:-2}"
API_SERVER_MODULE="${RVV_API_SERVER_MODULE:-vllm.entrypoints.openai.api_server}"
SERVED_MODEL_NAME="${RVV_SERVED_MODEL_NAME:-rvv_sft_final_mixed_unique_v1_20260319}"
API_KEY="${RVV_OPENAI_API_KEY:-rvv-local-key}"
DEFAULT_TEMPERATURE="${RVV_DEFAULT_TEMPERATURE:-0.1}"
DEFAULT_MAX_NEW_TOKENS="${RVV_DEFAULT_MAX_NEW_TOKENS:-8000}"
TORCH_ALLOC_CONF="${RVV_TORCH_ALLOC_CONF:-expandable_segments:True}"
DEFAULT_MODEL_PATH="${ROOT_DIR}/rvv_sft_final_mixed_unique_v1_20260319/merged"
MODEL_PATH="${RVV_MODEL_PATH:-${QWEN_MODEL_PATH:-${DEFAULT_MODEL_PATH}}}"
DEFAULT_PYTHON_BIN="python"
if [[ -x "${ROOT_DIR}/../.venv/bin/python" ]]; then
  DEFAULT_PYTHON_BIN="${ROOT_DIR}/../.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  DEFAULT_PYTHON_BIN="python3"
fi
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON_BIN}}"
TAIL_LINES="${RVV_SERVER_LOG_TAIL_LINES:-120}"
ADVERTISED_HOST="${RVV_ADVERTISED_HOST:-}"
DISABLE_CUSTOM_ALL_REDUCE="${RVV_DISABLE_CUSTOM_ALL_REDUCE:-1}"
ENFORCE_EAGER="${RVV_ENFORCE_EAGER:-0}"

pid_file="${PID_DIR}/${SERVER_NAME}.pid"
log_file="${LOG_DIR}/${SERVER_NAME}.log"
work_dir="${RUN_DIR}/${SERVER_NAME}"

have_command() {
  local candidate="$1"
  if [[ "${candidate}" == */* ]]; then
    [[ -x "${candidate}" ]]
    return
  fi
  command -v "${candidate}" >/dev/null 2>&1
}

fail() {
  echo "$1" >&2
  exit 1
}

resolve_model_path() {
  "${PYTHON_BIN}" - "${MODEL_PATH}" <<'PY'
import os
import sys

print(os.path.abspath(sys.argv[1]))
PY
}

resolve_max_model_len() {
  if [[ -n "${RVV_MAX_MODEL_LEN:-}" ]]; then
    echo "${RVV_MAX_MODEL_LEN}"
    return 0
  fi

  local config_path="${MODEL_PATH}/config.json"
  if [[ -f "${config_path}" ]]; then
    "${PYTHON_BIN}" - "${config_path}" <<'PY'
import json
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
try:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
except Exception:
    print("32768")
    raise SystemExit(0)

value = payload.get("max_position_embeddings")
if isinstance(value, int) and value > 0:
    print(value)
else:
    print("32768")
PY
    return 0
  fi

  echo "32768"
}

resolve_generation_override() {
  "${PYTHON_BIN}" - "${DEFAULT_TEMPERATURE}" "${DEFAULT_MAX_NEW_TOKENS}" <<'PY'
import json
import sys

temperature = float(sys.argv[1])
max_new_tokens = int(sys.argv[2])
print(json.dumps({
    "temperature": temperature,
    "max_new_tokens": max_new_tokens,
}, separators=(",", ":")))
PY
}

resolve_advertised_host() {
  if [[ -n "${ADVERTISED_HOST}" ]]; then
    echo "${ADVERTISED_HOST}"
    return 0
  fi
  if [[ "${HOST}" != "0.0.0.0" ]]; then
    echo "${HOST}"
    return 0
  fi

  local detected
  detected="$(hostname -I 2>/dev/null | awk '{print $1}')"
  if [[ -n "${detected}" ]]; then
    echo "${detected}"
    return 0
  fi
  echo "127.0.0.1"
}

ensure_ready() {
  have_command curl || fail "missing command: curl"
  have_command "${PYTHON_BIN}" || fail "python executable not found: ${PYTHON_BIN}"
  [[ -e "${MODEL_PATH}" ]] || fail "model path not found: ${MODEL_PATH}"
  "${PYTHON_BIN}" -c "import vllm" >/dev/null 2>&1 || fail "missing python module: vllm"
  local device_count
  device_count="$(awk -F',' '{print NF}' <<< "${CUDA_DEVICES}")"
  [[ "${device_count}" == "${TENSOR_PARALLEL_SIZE}" ]] || fail "RVV_CUDA_VISIBLE_DEVICES count (${device_count}) must match RVV_TENSOR_PARALLEL_SIZE (${TENSOR_PARALLEL_SIZE})"
}

is_running() {
  if [[ ! -f "${pid_file}" ]]; then
    return 1
  fi

  local pid
  pid="$(cat "${pid_file}")"
  if kill -0 "${pid}" 2>/dev/null; then
    local stat
    stat="$(ps -o stat= -p "${pid}" 2>/dev/null | tr -d '[:space:]' || true)"
    [[ -n "${stat}" && "${stat}" != Z* ]]
    return
  fi

  rm -f "${pid_file}"
  return 1
}

start_server() {
  ensure_ready
  MODEL_PATH="$(resolve_model_path)"
  local max_model_len
  max_model_len="$(resolve_max_model_len)"
  local generation_override
  generation_override="$(resolve_generation_override)"

  mkdir -p "${PID_DIR}" "${LOG_DIR}" "${RUN_DIR}" "${work_dir}"

  if is_running; then
    echo "${SERVER_NAME} already running on pid $(cat "${pid_file}")"
    echo "base_url=http://$(resolve_advertised_host):${PORT}/v1"
    return 0
  fi

  (
    cd "${work_dir}"
    export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
    export TOKENIZERS_PARALLELISM=false
    export PYTORCH_CUDA_ALLOC_CONF="${TORCH_ALLOC_CONF}"
    command=(
      "${PYTHON_BIN}"
      -m
      "${API_SERVER_MODULE}"
      --model
      "${MODEL_PATH}"
      --served-model-name
      "${SERVED_MODEL_NAME}"
      --host
      "${HOST}"
      --port
      "${PORT}"
      --dtype
      "${DTYPE}"
      --tensor-parallel-size
      "${TENSOR_PARALLEL_SIZE}"
      --gpu-memory-utilization
      "${GPU_MEMORY_UTILIZATION}"
      --max-num-seqs
      "${MAX_NUM_SEQS}"
      --max-model-len
      "${max_model_len}"
      --api-key
      "${API_KEY}"
      --generation-config
      "vllm"
      --override-generation-config
      "${generation_override}"
      --enable-prefix-caching
      --disable-log-stats
    )
    if [[ "${MAX_NUM_BATCHED_TOKENS}" != "0" ]]; then
      command+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
    fi
    if [[ "${DISABLE_CUSTOM_ALL_REDUCE}" == "1" ]]; then
      command+=(--disable-custom-all-reduce)
    fi
    if [[ "${ENFORCE_EAGER}" == "1" ]]; then
      command+=(--enforce-eager)
    fi
    if command -v setsid >/dev/null 2>&1; then
      setsid "${command[@]}" </dev/null >"${log_file}" 2>&1 &
    else
      nohup "${command[@]}" </dev/null >"${log_file}" 2>&1 &
    fi
    echo $! > "${pid_file}"
  )

  local pid
  pid="$(cat "${pid_file}")"
  local elapsed=0
  until curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || curl -fsS "http://${HOST}:${PORT}/health" >/dev/null 2>&1; do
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

  local advertised_host
  advertised_host="$(resolve_advertised_host)"
  echo "started ${SERVER_NAME}"
  echo "pid=${pid}"
  echo "model_path=${MODEL_PATH}"
  echo "cuda_visible_devices=${CUDA_DEVICES}"
  echo "tensor_parallel_size=${TENSOR_PARALLEL_SIZE}"
  echo "base_url=http://${advertised_host}:${PORT}/v1"
  echo "served_model_name=${SERVED_MODEL_NAME}"
  echo "default_temperature=${DEFAULT_TEMPERATURE}"
  echo "default_max_new_tokens=${DEFAULT_MAX_NEW_TOKENS}"
  echo "api_key_configured=yes"
  echo "disable_custom_all_reduce=${DISABLE_CUSTOM_ALL_REDUCE}"
  echo "enforce_eager=${ENFORCE_EAGER}"
  echo "log_file=${log_file}"
}

stop_server() {
  if ! is_running; then
    echo "${SERVER_NAME} is not running"
    return 0
  fi

  local pid
  pid="$(cat "${pid_file}")"
  kill "${pid}" 2>/dev/null || true
  local elapsed=0
  local grace_s="${RVV_SERVER_KILL_GRACE_S:-20}"
  while kill -0 "${pid}" 2>/dev/null; do
    if (( elapsed >= grace_s )); then
      kill -9 "${pid}" 2>/dev/null || true
      break
    fi
    sleep 1
    ((elapsed += 1))
  done
  rm -f "${pid_file}"
  echo "stopped ${SERVER_NAME} pid ${pid}"
}

status_server() {
  MODEL_PATH="$(resolve_model_path)"
  echo "server_name=${SERVER_NAME}"
  echo "model_path=${MODEL_PATH}"
  echo "log_file=${log_file}"
  echo "pid_file=${pid_file}"
  echo "base_url=http://$(resolve_advertised_host):${PORT}/v1"
  echo "served_model_name=${SERVED_MODEL_NAME}"
  echo "default_temperature=${DEFAULT_TEMPERATURE}"
  echo "default_max_new_tokens=${DEFAULT_MAX_NEW_TOKENS}"
  echo "cuda_visible_devices=${CUDA_DEVICES}"
  echo "tensor_parallel_size=${TENSOR_PARALLEL_SIZE}"
  echo "disable_custom_all_reduce=${DISABLE_CUSTOM_ALL_REDUCE}"
  echo "enforce_eager=${ENFORCE_EAGER}"
  if is_running; then
    echo "status=running"
    echo "pid=$(cat "${pid_file}")"
  else
    echo "status=stopped"
  fi
}

logs_server() {
  if [[ ! -f "${log_file}" ]]; then
    echo "log file not found: ${log_file}" >&2
    exit 1
  fi
  tail -n "${TAIL_LINES}" "${log_file}"
}

case "${1:-start}" in
  start)
    start_server
    ;;
  stop)
    stop_server
    ;;
  restart)
    stop_server
    start_server
    ;;
  status)
    status_server
    ;;
  logs)
    logs_server
    ;;
  *)
    echo "usage: $0 {start|stop|restart|status|logs}" >&2
    exit 1
    ;;
esac
