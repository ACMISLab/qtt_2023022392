#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FINETUNING_DIR="$(cd "${ROOT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
CONFIG_PATH="${RVV_SFT_CONFIG:-${ROOT_DIR}/configs/train_plus_api_20260403_fullrepro.json}"
RUN_ID="${RVV_SFT_RUN_ID:-rvv_sft_plus_api_20260403_fullrepro}"
DATASET_DIR="${RVV_SFT_DATASET_DIR:-${FINETUNING_DIR}/data/dataset/optimized_shared_success_plus_api_20260403T043843Z}"
OUTPUT_ROOT="${RVV_SFT_OUTPUT_ROOT:-${FINETUNING_DIR}/models}"
NPROC_PER_NODE="${RVV_SFT_NPROC_PER_NODE:-2}"
CUDA_VISIBLE_DEVICES_VALUE="${RVV_SFT_CUDA_VISIBLE_DEVICES:-0,1}"
DO_MERGE="${RVV_SFT_DO_MERGE:-1}"
RESUME_FROM_CHECKPOINT="${RVV_SFT_RESUME_FROM_CHECKPOINT:-}"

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

if [[ -z "${QWEN_MODEL_PATH:-}" ]]; then
  echo "QWEN_MODEL_PATH is required" >&2
  exit 1
fi
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "config file not found: ${CONFIG_PATH}" >&2
  exit 1
fi
if [[ ! -d "${DATASET_DIR}" ]]; then
  echo "dataset directory not found: ${DATASET_DIR}" >&2
  exit 1
fi

require_command "${PYTHON_BIN}"
require_command "${TORCHRUN_BIN}"
require_module torch
require_module transformers
require_module peft
require_module datasets
require_module accelerate
require_module safetensors

RUN_DIR="${OUTPUT_ROOT}/${RUN_ID}"
LOG_DIR="${RUN_DIR}/logs"
LOG_FILE="${LOG_DIR}/train.log"
mkdir -p "${LOG_DIR}"

command=(
  "${TORCHRUN_BIN}"
  --standalone
  --nproc_per_node="${NPROC_PER_NODE}"
  -m
  rvv_sft.train_sft
  --config
  "${CONFIG_PATH}"
  --model-path
  "${QWEN_MODEL_PATH}"
  --dataset-dir
  "${DATASET_DIR}"
  --output-dir
  "${OUTPUT_ROOT}"
  --run-id
  "${RUN_ID}"
)

if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
  command+=(
    --resume-from-checkpoint
    "${RESUME_FROM_CHECKPOINT}"
  )
fi
if [[ "${DO_MERGE}" == "0" ]]; then
  command+=(--no-merge)
fi

(
  cd "${ROOT_DIR}"
  export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
  export TOKENIZERS_PARALLELISM=false
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_VALUE}"
  export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
  export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
  set +e
  "${command[@]}" 2>&1 | tee "${LOG_FILE}"
  status="${PIPESTATUS[0]}"
  set -e
  exit "${status}"
)
