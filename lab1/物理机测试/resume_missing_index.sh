#!/usr/bin/env bash
set -u

# Resume index-build tests by filling only missing rows in results/results_all.csv.

PG_USER="${PG_USER:-qtt}"
PG_PORT="${PG_PORT:-5432}"
PG_DIR="${PG_DIR:-/home/qtt/worksapces/pg/pgBuild/}"
DB_NAME="${DB_NAME:-lab3}"
ARCH="${ARCH:-riscv}"
CGROUP_NAME="${CGROUP_NAME:-pg_limits}"
MEMORY_LIMIT="${MEMORY_LIMIT:-16}"
CPU_LIST="${CPU_LIST:-0-7}"
PERF_STAT_G_MODE="${PERF_STAT_G_MODE:-enable}"

DATASETS="${DATASETS:-NYTimes SIFT GIST COCO}"
INDEX_TYPES="${INDEX_TYPES:-ivfflat hnsw}"
GOAL_NORMAL="${GOAL_NORMAL:-5}"
GOAL_PERF_RECORD="${GOAL_PERF_RECORD:-2}"
GOAL_PERF_STAT="${GOAL_PERF_STAT:-2}"

get_perf_stat_args() {
    case "$PERF_STAT_G_MODE" in
        enable) echo "--support_perf_stat_g" ;;
        disable) echo "--no_support_perf_stat_g" ;;
        auto|*) echo "" ;;
    esac
}

current_count() {
    local dataset="$1"
    local index_type="$2"
    local result_type="$3"
    python3 - "$dataset" "$index_type" "$result_type" <<'PY'
import csv
import os
import sys

dataset, index_type, result_type = sys.argv[1:4]
csv_path = os.path.join("results", "results_all.csv")
count = 0

if os.path.exists(csv_path):
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if (
                row.get("dataset") == dataset
                and row.get("index_type") == index_type
                and row.get("type") == result_type
            ):
                count += 1

print(count)
PY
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
        none) ;;
        record) extra_args+=(--perf_record) ;;
        stat) extra_args+=(--perf_stat) ;;
        *) echo "未知模式: $mode"; return 2 ;;
    esac

    if [ -n "$perf_stat_args" ]; then
        extra_args+=("$perf_stat_args")
    fi

    echo "======================================================"
    echo "补跑索引构建: dataset=${dataset}, index=${index_type}, type=${mode}, runs=${runs}"
    echo "======================================================"
    python3 index_build_test.py "${dataset}" \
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

setup_cgroup() {
    if [ -x ./setup_pg_cgroup.sh ]; then
        ./setup_pg_cgroup.sh -m "${MEMORY_LIMIT}" -p "${CPU_LIST}" -u "${PG_USER}" -g "${CGROUP_NAME}"
    fi
}

main() {
    echo "=============== 索引构建续跑配置 ==============="
    echo "DATASETS=${DATASETS}"
    echo "INDEX_TYPES=${INDEX_TYPES}"
    echo "GOAL_NORMAL=${GOAL_NORMAL}, GOAL_PERF_RECORD=${GOAL_PERF_RECORD}, GOAL_PERF_STAT=${GOAL_PERF_STAT}"
    echo "PERF_STAT_G_MODE=${PERF_STAT_G_MODE}"
    echo "================================================"

    setup_cgroup

    local completed=0
    local failed=0

    for dataset in ${DATASETS}; do
        for index_type in ${INDEX_TYPES}; do
            local current missing

            current=$(current_count "${dataset}" "${index_type}" none)
            missing=$((GOAL_NORMAL - current))
            if [ "$missing" -gt 0 ]; then
                if run_index_case "${dataset}" "${index_type}" none "${missing}"; then
                    completed=$((completed + 1))
                else
                    failed=$((failed + 1))
                fi
                sleep 30
            else
                echo "跳过: ${dataset} ${index_type} none 已有 ${current}/${GOAL_NORMAL}"
            fi

            current=$(current_count "${dataset}" "${index_type}" record)
            missing=$((GOAL_PERF_RECORD - current))
            if [ "$missing" -gt 0 ]; then
                if run_index_case "${dataset}" "${index_type}" record "${missing}"; then
                    completed=$((completed + 1))
                else
                    failed=$((failed + 1))
                fi
                sleep 30
            else
                echo "跳过: ${dataset} ${index_type} record 已有 ${current}/${GOAL_PERF_RECORD}"
            fi

            current=$(current_count "${dataset}" "${index_type}" stat)
            missing=$((GOAL_PERF_STAT - current))
            if [ "$missing" -gt 0 ]; then
                if run_index_case "${dataset}" "${index_type}" stat "${missing}"; then
                    completed=$((completed + 1))
                else
                    failed=$((failed + 1))
                fi
                sleep 60
            else
                echo "跳过: ${dataset} ${index_type} stat 已有 ${current}/${GOAL_PERF_STAT}"
            fi
        done
    done

    echo "索引构建续跑完成: completed=${completed}, failed=${failed}"
    if [ "${failed}" -ne 0 ]; then
        exit 1
    fi
}

main "$@"
