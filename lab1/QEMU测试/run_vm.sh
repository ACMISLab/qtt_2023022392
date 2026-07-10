#!/usr/bin/env bash
set -euo pipefail

# Thin wrapper around control_vm.py for Linux QEMU hosts.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_DIR="${BASE_DIR:-${RISCV_ROOT:-${HOME}/riscv}}"
QEMU_ROOT="${QEMU_ROOT:-${BASE_DIR}/qemu-9.0.2}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/control_vm.py" \
  --base-dir "${BASE_DIR}" \
  --qemu-root "${QEMU_ROOT}" \
  "$@"
