#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_DIR="${QWEN_PID_DIR:-${ROOT_DIR}/outputs/eval/server/pids}"
SERVER_NAME="${QWEN_SERVER_NAME:-qwen}"
pid_file="${PID_DIR}/${SERVER_NAME}.pid"
kill_grace_s="${QWEN_SERVER_KILL_GRACE_S:-10}"

if [[ ! -f "${pid_file}" ]]; then
  echo "no pid file for ${SERVER_NAME}"
  exit 0
fi

pid="$(cat "${pid_file}")"
if kill -0 "${pid}" 2>/dev/null; then
  kill "${pid}"
  elapsed=0
  while kill -0 "${pid}" 2>/dev/null; do
    if (( elapsed >= kill_grace_s )); then
      kill -9 "${pid}" 2>/dev/null || true
      break
    fi
    sleep 1
    ((elapsed += 1))
  done
  echo "stopped ${SERVER_NAME} pid ${pid}"
else
  echo "${SERVER_NAME} pid ${pid} is not running"
fi
rm -f "${pid_file}"
exit 0
