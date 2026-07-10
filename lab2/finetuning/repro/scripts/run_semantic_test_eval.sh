#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FINETUNING_DIR="$(cd "${ROOT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
START_SCRIPT="${ROOT_DIR}/scripts/start_model_server.sh"
STOP_SCRIPT="${ROOT_DIR}/scripts/stop_model_server.sh"
EVAL_SCRIPT="${ROOT_DIR}/scripts/eval_semantic_testset.py"

LABEL="${1:-}"
MODEL_PATH="${2:-}"

have_command() {
  local candidate="$1"
  if [[ "${candidate}" == */* ]]; then
    [[ -x "${candidate}" ]]
    return
  fi
  command -v "${candidate}" >/dev/null 2>&1
}

require_command() {
  local candidate="$1"
  if ! have_command "${candidate}"; then
    echo "required executable not found: ${candidate}" >&2
    exit 1
  fi
}

require_module() {
  local module_name="$1"
  if ! "${PYTHON_BIN}" -c "import ${module_name}" >/dev/null 2>&1; then
    echo "missing python module: ${module_name}" >&2
    exit 1
  fi
}

if [[ -z "${LABEL}" || -z "${MODEL_PATH}" ]]; then
  echo "usage: $0 <label> <model-path>" >&2
  exit 1
fi
if [[ ! -e "${MODEL_PATH}" ]]; then
  echo "model path not found: ${MODEL_PATH}" >&2
  exit 1
fi

require_command "${PYTHON_BIN}"
require_command curl
require_command "${START_SCRIPT}"
require_command "${STOP_SCRIPT}"
require_command riscv64-none-linux-gnu-gcc
require_command qemu-riscv64
require_module vllm

DATASET_PATH="${RVV_SFT_EVAL_DATASET_PATH:-${FINETUNING_DIR}/data/dataset/optimized_shared_success_plus_api_20260403T043843Z/dataset.test.jsonl}"
OUTPUT_DIR="${RVV_SFT_EVAL_OUTPUT_DIR:-${FINETUNING_DIR}/models/eval_outputs}"
CONFIG_PATH="${RVV_SFT_EVAL_CONFIG:-${ROOT_DIR}/configs/semantic_eval_test.json}"
SERVER_NAME="${RVV_SFT_EVAL_SERVER_NAME:-repro_eval}"
HOST="${RVV_SFT_EVAL_HOST:-127.0.0.1}"
PORT="${RVV_SFT_EVAL_PORT:-8000}"
GPU="${RVV_SFT_EVAL_GPU:-0}"
PARALLEL_WORKERS="${RVV_SFT_EVAL_PARALLEL_WORKERS:-4}"
TIMEOUT_S="${RVV_SFT_EVAL_TIMEOUT_S:-300}"
SERVED_MODEL_NAME="${RVV_SFT_EVAL_SERVED_MODEL_NAME:-Qwen2.5-Coder-7B-Instruct}"
MAX_NUM_SEQS="${RVV_SFT_EVAL_MAX_NUM_SEQS:-12}"
GPU_MEMORY_UTILIZATION="${RVV_SFT_EVAL_GPU_MEMORY_UTILIZATION:-0.8}"
MAX_MODEL_LEN="${RVV_SFT_EVAL_MAX_MODEL_LEN:-}"
PID_DIR="${RVV_SFT_EVAL_PID_DIR:-${ROOT_DIR}/outputs/eval/server/pids}"
LOG_DIR="${RVV_SFT_EVAL_LOG_DIR:-${ROOT_DIR}/outputs/eval/server/logs}"
RUN_DIR="${RVV_SFT_EVAL_RUN_DIR:-${ROOT_DIR}/outputs/eval/server/runtime}"

mkdir -p "${OUTPUT_DIR}" "${PID_DIR}" "${LOG_DIR}" "${RUN_DIR}"

cleanup() {
  env \
    QWEN_PID_DIR="${PID_DIR}" \
    QWEN_SERVER_NAME="${SERVER_NAME}" \
    "${STOP_SCRIPT}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

cleanup

start_env=(
  "PYTHON_BIN=${PYTHON_BIN}"
  "QWEN_MODEL_PATH=${MODEL_PATH}"
  "QWEN_PID_DIR=${PID_DIR}"
  "QWEN_LOG_DIR=${LOG_DIR}"
  "QWEN_RUN_DIR=${RUN_DIR}"
  "QWEN_SERVER_NAME=${SERVER_NAME}"
  "QWEN_SERVER_HOST=${HOST}"
  "QWEN_SERVER_PORT=${PORT}"
  "QWEN_CUDA_VISIBLE_DEVICES=${GPU}"
  "QWEN_MAX_NUM_SEQS=${MAX_NUM_SEQS}"
  "QWEN_GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION}"
  "QWEN_SERVED_MODEL_NAME=${SERVED_MODEL_NAME}"
)
if [[ -n "${MAX_MODEL_LEN}" ]]; then
  start_env+=("QWEN_MAX_MODEL_LEN=${MAX_MODEL_LEN}")
fi

(
  cd "${ROOT_DIR}"
  export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
  env "${start_env[@]}" "${START_SCRIPT}"
  "${PYTHON_BIN}" "${EVAL_SCRIPT}" \
    --config "${CONFIG_PATH}" \
    --dataset-path "${DATASET_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --label "${LABEL}" \
    --source model \
    --base-url "http://${HOST}:${PORT}/v1" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --timeout-s "${TIMEOUT_S}" \
    --parallel-workers "${PARALLEL_WORKERS}"
)
