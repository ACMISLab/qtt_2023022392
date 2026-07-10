#!/usr/bin/env bash
set -u

# PostgreSQL/pgvector index build end-to-end runner.
# Defaults target Milk-V M1 lab3 with vector-valued *_vec tables.

PG_USER="${PG_USER:-qtt}"
PG_PORT="${PG_PORT:-5433}"
PG_DIR="${PG_DIR:-/home/qtt/worksapces/pg/pgBuild_ch3/}"
PG_DATA="${PG_DATA:-${PG_DIR}/data}"
PG_LOG="${PG_LOG:-${PG_DIR}/logfile}"
DB_NAME="${DB_NAME:-lab3}"
ARCH="${ARCH:-riscv}"
CGROUP_NAME="${CGROUP_NAME:-pg_limits}"
MEMORY_LIMIT="${MEMORY_LIMIT:-16}"
CPU_LIST="${CPU_LIST:-0-7}"
PERF_STAT_G_MODE="${PERF_STAT_G_MODE:-enable}"

DATASETS=(${DATASETS_OVERRIDE:-NYTimes SIFT GIST COCO})
INDEX_TYPES=(${INDEX_TYPES_OVERRIDE:-ivfflat hnsw})
NORMAL_RUNS="${NORMAL_RUNS:-5}"
PERF_RECORD_RUNS="${PERF_RECORD_RUNS:-2}"
PERF_STAT_RUNS="${PERF_STAT_RUNS:-2}"
RUN_NORMAL="${RUN_NORMAL:-1}"
RUN_PERF_RECORD="${RUN_PERF_RECORD:-1}"
RUN_PERF_STAT="${RUN_PERF_STAT:-1}"

get_perf_stat_args() {
    case "$PERF_STAT_G_MODE" in
        enable) echo "--support_perf_stat_g" ;;
        disable) echo "--no_support_perf_stat_g" ;;
        auto|*) echo "" ;;
    esac
}

check_postgres_running() {
  echo "检查PostgreSQL服务器状态..."
  if su "${PG_USER}" -c "${PG_DIR}/bin/pg_isready -p ${PG_PORT} -d ${DB_NAME}" > /dev/null 2>&1; then
    echo "PostgreSQL服务器已经在运行"
    return 0
  fi
  echo "PostgreSQL服务器未运行"
  return 1
}

start_postgres() {
  echo "正在启动PostgreSQL服务器..."
  (cd "${PG_DIR}" && su "${PG_USER}" -c "./bin/pg_ctl -D ${PG_DATA} -l ${PG_LOG} start")
  sleep 20
}

run_index_case() {
    local dataset="$1"
    local index_type="$2"
    local mode="$3"
    local runs="$4"
    local extra_args=()
    local perf_stat_args
    perf_stat_args=$(get_perf_stat_args)

    case "$mode" in
        normal) ;;
        perf_record) extra_args+=(--perf_record) ;;
        perf_stat) extra_args+=(--perf_stat) ;;
        *) echo "未知模式: $mode"; return 2 ;;
    esac

    if [ -n "$perf_stat_args" ]; then
        extra_args+=("$perf_stat_args")
    fi

    echo "======================================================"
    echo "索引构建: dataset=${dataset}, index=${index_type}, mode=${mode}, runs=${runs}"
    echo "======================================================"
    python index_build_test.py "${dataset}" \
        --pg_user "${PG_USER}" \
        --pg_port "${PG_PORT}" \
        --db_name "${DB_NAME}" \
        --pg_dir "${PG_DIR}" \
        --concurrent 0 \
        --index_type "${index_type}" \
        --runs "${runs}" \
        --arch "${ARCH}" \
        "${extra_args[@]}"
}

echo "=============== 索引构建测试配置 ==============="
echo "PG_USER=${PG_USER}"
echo "PG_PORT=${PG_PORT}"
echo "DB_NAME=${DB_NAME}"
echo "PG_DIR=${PG_DIR}"
echo "ARCH=${ARCH}"
echo "DATASETS=${DATASETS[*]}"
echo "INDEX_TYPES=${INDEX_TYPES[*]}"
echo "RUN_NORMAL=${RUN_NORMAL}, RUN_PERF_RECORD=${RUN_PERF_RECORD}, RUN_PERF_STAT=${RUN_PERF_STAT}"
echo "PERF_STAT_G_MODE=${PERF_STAT_G_MODE}"
echo "================================================"

if ! check_postgres_running; then
  start_postgres
  if ! check_postgres_running; then
    echo "无法启动PostgreSQL服务器，退出测试"
    exit 1
  fi
fi

./setup_pg_cgroup.sh -m "${MEMORY_LIMIT}" -p "${CPU_LIST}" -u "${PG_USER}" -g "${CGROUP_NAME}"

completed=0
failed=0

for dataset in "${DATASETS[@]}"; do
    for index_type in "${INDEX_TYPES[@]}"; do
        if [ "${RUN_NORMAL}" = "1" ]; then
            if run_index_case "${dataset}" "${index_type}" normal "${NORMAL_RUNS}"; then
                completed=$((completed + 1))
            else
                failed=$((failed + 1))
            fi
            sleep 30
        fi

        if [ "${RUN_PERF_RECORD}" = "1" ]; then
            if run_index_case "${dataset}" "${index_type}" perf_record "${PERF_RECORD_RUNS}"; then
                completed=$((completed + 1))
            else
                failed=$((failed + 1))
            fi
            sleep 30
        fi

        if [ "${RUN_PERF_STAT}" = "1" ]; then
            if run_index_case "${dataset}" "${index_type}" perf_stat "${PERF_STAT_RUNS}"; then
                completed=$((completed + 1))
            else
                failed=$((failed + 1))
            fi
            sleep 60
        fi
    done
done

echo "索引构建测试完成: completed=${completed}, failed=${failed}"
if [ "${failed}" -ne 0 ]; then
    exit 1
fi
