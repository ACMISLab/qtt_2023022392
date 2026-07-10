#!/usr/bin/env bash
set -u

# PostgreSQL/pgvector search end-to-end runner.

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

MACHINE_NAME="${1:-}"
NON_INTERACTIVE="${2:-}"

if [ -z "$MACHINE_NAME" ]; then
    echo -e "${RED}错误: 请提供机器名作为参数!${NC}"
    echo "用法: $0 <机器名> [non-interactive]"
    exit 1
fi

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MAIN_RESULTS_DIR="${RESULT_ROOT:-search_results_${MACHINE_NAME}_${TIMESTAMP}}"
mkdir -p "${MAIN_RESULTS_DIR}"
AGGREGATE_CSV="${AGGREGATE_CSV:-${MAIN_RESULTS_DIR}/aggregate_results.csv}"

PG_USER="${PG_USER:-qtt}"
PG_PORT="${PG_PORT:-5433}"
PG_DIR="${PG_DIR:-/home/qtt/worksapces/pg/pgBuild_ch3/}"
PG_DATA="${PG_DATA:-${PG_DIR}/data}"
PG_LOG="${PG_LOG:-${PG_DIR}/logfile}"
DB_NAME="${DB_NAME:-lab3}"
CGROUP_NAME="${CGROUP_NAME:-pg_limits}"
MEMORY_LIMIT="${MEMORY_LIMIT:-16}"
CPU_LIST="${CPU_LIST:-0-7}"
PERF_STAT_G_MODE="${PERF_STAT_G_MODE:-enable}"

CONCURRENCY_LEVELS="${CONCURRENCY_LEVELS:-1}"
INDEX_TYPES="${INDEX_TYPES:-ivfflat hnsw}"
EXECUTION_TIME="${EXECUTION_TIME:-180}"
TOP_K="${TOP_K:-100}"
DATASETS="${DATASETS:-NYTimes SIFT GIST COCO}"
ARCH="${ARCH:-riscv}"
NORMAL_RUNS="${NORMAL_RUNS:-3}"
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
  echo -e "${BLUE}检查PostgreSQL服务器状态...${NC}"
  if su "${PG_USER}" -c "${PG_DIR}/bin/pg_isready -p ${PG_PORT} -d ${DB_NAME}" > /dev/null 2>&1; then
    echo -e "${GREEN}PostgreSQL服务器已经在运行${NC}"
    return 0
  fi
  echo -e "${YELLOW}PostgreSQL服务器未运行${NC}"
  return 1
}

start_postgres() {
  echo -e "${YELLOW}正在启动PostgreSQL服务器...${NC}"
  (cd "${PG_DIR}" && su "${PG_USER}" -c "./bin/pg_ctl -D ${PG_DATA} -l ${PG_LOG} start")
  sleep 20
}

setup_cgroup() {
    echo -e "${GREEN}设置PostgreSQL控制组...${NC}"
    ./setup_pg_cgroup.sh -m "${MEMORY_LIMIT}" -p "${CPU_LIST}" -u "${PG_USER}" -g "${CGROUP_NAME}"
}

show_config() {
    echo -e "${BLUE}=============== 查询测试配置 ===============${NC}"
    echo "PG_USER=${PG_USER}"
    echo "PG_PORT=${PG_PORT}"
    echo "DB_NAME=${DB_NAME}"
    echo "PG_DIR=${PG_DIR}"
    echo "CGROUP_NAME=${CGROUP_NAME}"
    echo "DATASETS=${DATASETS}"
    echo "INDEX_TYPES=${INDEX_TYPES}"
    echo "CONCURRENCY_LEVELS=${CONCURRENCY_LEVELS}"
    echo "EXECUTION_TIME=${EXECUTION_TIME}"
    echo "TOP_K=${TOP_K}"
    echo "RUN_NORMAL=${RUN_NORMAL}, RUN_PERF_RECORD=${RUN_PERF_RECORD}, RUN_PERF_STAT=${RUN_PERF_STAT}"
    echo "MAIN_RESULTS_DIR=${MAIN_RESULTS_DIR}"
    echo "AGGREGATE_CSV=${AGGREGATE_CSV}"
    echo "PERF_STAT_G_MODE=${PERF_STAT_G_MODE}"
    echo -e "${BLUE}============================================${NC}"
}

run_test() {
    local dataset="$1"
    local index_type="$2"
    local test_type="$3"
    local runs="$4"
    local perf_stat_args
    perf_stat_args=$(get_perf_stat_args)

    local result_subdir="${MAIN_RESULTS_DIR}/${test_type}_${dataset}_${index_type}"
    mkdir -p "${result_subdir}"

    local cmd=(
        python search_test.py
        --cgroup_name "${CGROUP_NAME}"
        --pg_user "${PG_USER}"
        --pg_port "${PG_PORT}"
        --db_name "${DB_NAME}"
        --result_dir "${result_subdir}"
        --pg_dir "${PG_DIR}"
        --concurrency ${CONCURRENCY_LEVELS}
        --index_types "${index_type}"
        --execution_time "${EXECUTION_TIME}"
        --top_k "${TOP_K}"
        --arch "${ARCH}"
        --dataset "${dataset}"
        --num_runs "${runs}"
        --disable_smem
        --disable_mpstat
        --machine_name "${MACHINE_NAME}"
        --aggregate_csv "${AGGREGATE_CSV}"
    )

    case "${test_type}" in
        normal)
            cmd+=(--disable_perf_record --disable_perf_stat)
            ;;
        perf_record)
            cmd+=(--enable_perf_record --disable_perf_stat)
            ;;
        perf_stat)
            cmd+=(--disable_perf_record --enable_perf_stat)
            ;;
        *)
            echo "未知测试类型: ${test_type}"
            return 2
            ;;
    esac

    if [ -n "${perf_stat_args}" ]; then
        cmd+=("${perf_stat_args}")
    fi

    echo -e "${YELLOW}========== 查询测试: ${dataset} + ${index_type} + ${test_type} ==========${NC}"
    echo "命令: ${cmd[*]}"
    "${cmd[@]}"
}

main() {
    show_config

    if [ "${NON_INTERACTIVE}" != "non-interactive" ]; then
        echo -e "${YELLOW}是否继续测试? 这将需要较长时间完成 [y/N]${NC}"
        read -r answer
        if [[ ! "$answer" =~ ^[Yy]$ ]]; then
            echo -e "${RED}测试已取消${NC}"
            exit 0
        fi
    fi

    if ! check_postgres_running; then
        start_postgres
        if ! check_postgres_running; then
            echo -e "${RED}无法启动PostgreSQL服务器，退出测试${NC}"
            exit 1
        fi
    fi

    setup_cgroup

    local completed=0
    local failed=0

    for dataset in ${DATASETS}; do
        for index_type in ${INDEX_TYPES}; do
            if [ "${RUN_NORMAL}" = "1" ]; then
                if run_test "${dataset}" "${index_type}" normal "${NORMAL_RUNS}"; then
                    completed=$((completed + 1))
                else
                    failed=$((failed + 1))
                fi
            fi

            if [ "${RUN_PERF_RECORD}" = "1" ]; then
                if run_test "${dataset}" "${index_type}" perf_record "${PERF_RECORD_RUNS}"; then
                    completed=$((completed + 1))
                else
                    failed=$((failed + 1))
                fi
            fi

            if [ "${RUN_PERF_STAT}" = "1" ]; then
                if run_test "${dataset}" "${index_type}" perf_stat "${PERF_STAT_RUNS}"; then
                    completed=$((completed + 1))
                else
                    failed=$((failed + 1))
                fi
            fi

            echo -e "${BLUE}进度: completed=${completed}, failed=${failed}${NC}"
            sleep 30
        done
    done

    echo -e "${GREEN}查询测试完成: completed=${completed}, failed=${failed}${NC}"
    if [ "${failed}" -ne 0 ]; then
        exit 1
    fi
}

main "$@"
