#!/bin/bash
set -euo pipefail

# ============================================================================
# PostgreSQL/pgvector 索引构建性能测试自动化脚本
#
# 覆盖范围：
#   5 个数据集 x 2 种索引 x normal/perf_record/perf_stat
#
# 主要环境变量：
#   PG_OS_USER      运行 PostgreSQL 进程的 Linux 用户，默认 postgres
#   PGUSER          数据库用户，默认 postgres
#   PGHOST          数据库主机，默认 127.0.0.1
#   PGPORT          数据库端口，默认 5432
#   PGDATABASE      数据库名，默认 lab1
#   PG_PREFIX       PostgreSQL 安装目录，默认 $HOME/workspaces/pg/pgBuild
#   ARCH            架构标签，默认 riscv
#   CPU_LIST        cgroup CPU 列表，默认 0-7
#   MEMORY_LIMIT    cgroup 内存限制 GB，默认 16
#   PERF_STAT_G_MODE auto/enable/disable，默认 auto
#   DATASETS        数据集列表，默认 "NYTimes SIFT1M GloVe1M DEEP1M GIST1M"
#   INDEX_TYPES     索引列表，默认 "hnsw ivfflat"
# ============================================================================

PG_OS_USER="${PG_OS_USER:-postgres}"
PG_USER="${PGUSER:-postgres}"
PG_HOST="${PGHOST:-127.0.0.1}"
PG_PORT="${PGPORT:-5432}"
PG_DB="${PGDATABASE:-lab1}"
PG_DIR="${PG_PREFIX:-${PG_DIR:-$HOME/workspaces/pg/pgBuild}}"
PG_DATA="${PG_DATA:-$PG_DIR/data}"
PG_LOG="${PG_LOG:-$PG_DIR/logfile}"

ARCH="${ARCH:-riscv}"
CGROUP_NAME="${CGROUP_NAME:-pg_limits}"
MEMORY_LIMIT="${MEMORY_LIMIT:-16}"
CPU_LIST="${CPU_LIST:-0-7}"
PERF_STAT_G_MODE="${PERF_STAT_G_MODE:-auto}"

DATASETS_TEXT="${DATASETS:-NYTimes SIFT1M GloVe1M DEEP1M GIST1M}"
INDEX_TYPES_TEXT="${INDEX_TYPES:-hnsw ivfflat}"
read -r -a DATASET_LIST <<< "$DATASETS_TEXT"
read -r -a INDEX_TYPE_LIST <<< "$INDEX_TYPES_TEXT"

get_perf_stat_args() {
    case "$PERF_STAT_G_MODE" in
        enable)
            echo "--support_perf_stat_g"
            ;;
        disable)
            echo "--no_support_perf_stat_g"
            ;;
        auto|*)
            echo ""
            ;;
    esac
}

check_postgres_running() {
    echo "检查 PostgreSQL 状态..."
    if sudo -u "$PG_OS_USER" "$PG_DIR/bin/pg_isready" -h "$PG_HOST" -p "$PG_PORT" -d "$PG_DB" > /dev/null 2>&1; then
        echo "PostgreSQL 已运行"
        return 0
    fi
    echo "PostgreSQL 未运行"
    return 1
}

start_postgres() {
    echo "启动 PostgreSQL..."
    sudo -u "$PG_OS_USER" "$PG_DIR/bin/pg_ctl" -D "$PG_DATA" -l "$PG_LOG" start
    sleep 20
}

setup_cgroup() {
    echo "设置 cgroup: name=$CGROUP_NAME memory=${MEMORY_LIMIT}GB cpu=$CPU_LIST user=$PG_OS_USER"
    sudo ./setup_pg_cgroup.sh -m "$MEMORY_LIMIT" -p "$CPU_LIST" -u "$PG_OS_USER" -g "$CGROUP_NAME"
}

run_index_test() {
    local dataset="$1"
    local index_type="$2"
    local mode="$3"
    local perf_stat_args
    perf_stat_args="$(get_perf_stat_args)"

    local cmd=(
        python index_build_test.py "$dataset"
        --cgroup_name "$CGROUP_NAME"
        --pg_host "$PG_HOST"
        --pg_user "$PG_USER"
        --pg_port "$PG_PORT"
        --pg_db "$PG_DB"
        --pg_dir "$PG_DIR"
        --concurrent 0
        --index_type "$index_type"
        --arch "$ARCH"
    )

    case "$mode" in
        normal)
            cmd+=(--runs 3)
            ;;
        perf_record)
            cmd+=(--runs 1 --perf_record)
            ;;
        perf_stat)
            cmd+=(--runs 1 --perf_stat)
            ;;
    esac

    if [ -n "$perf_stat_args" ]; then
        cmd+=("$perf_stat_args")
    fi

    echo "======================================================"
    echo "索引构建测试: dataset=$dataset index=$index_type mode=$mode"
    echo "命令: ${cmd[*]}"
    echo "开始时间: $(date)"
    set +e
    "${cmd[@]}"
    local status=$?
    set -e
    echo "结束时间: $(date)"
    sleep 60
    return "$status"
}

show_config() {
    echo "=============== 索引构建测试配置 ==============="
    echo "PG_OS_USER=$PG_OS_USER"
    echo "PGUSER=$PG_USER"
    echo "PGHOST=$PG_HOST"
    echo "PGPORT=$PG_PORT"
    echo "PGDATABASE=$PG_DB"
    echo "PG_DIR=$PG_DIR"
    echo "ARCH=$ARCH"
    echo "CGROUP_NAME=$CGROUP_NAME"
    echo "MEMORY_LIMIT=$MEMORY_LIMIT"
    echo "CPU_LIST=$CPU_LIST"
    echo "PERF_STAT_G_MODE=$PERF_STAT_G_MODE"
    echo "DATASETS=${DATASET_LIST[*]}"
    echo "INDEX_TYPES=${INDEX_TYPE_LIST[*]}"
    echo "================================================"
}

main() {
    show_config

    if ! check_postgres_running; then
        start_postgres
        check_postgres_running
    fi

    setup_cgroup

    local total_tests=$(( ${#DATASET_LIST[@]} * ${#INDEX_TYPE_LIST[@]} * 3 ))
    local completed_tests=0
    local failed_tests=0
    local start_time
    start_time=$(date +%s)

    for dataset in "${DATASET_LIST[@]}"; do
        for index_type in "${INDEX_TYPE_LIST[@]}"; do
            for mode in normal perf_record perf_stat; do
                if run_index_test "$dataset" "$index_type" "$mode"; then
                    completed_tests=$((completed_tests + 1))
                else
                    failed_tests=$((failed_tests + 1))
                fi
                echo "进度: $completed_tests/$total_tests, 失败: $failed_tests"
            done
        done
    done

    local end_time duration
    end_time=$(date +%s)
    duration=$((end_time - start_time))
    echo "索引构建测试完成：成功 $completed_tests，失败 $failed_tests，总耗时 ${duration}s"

    if [ "$failed_tests" -ne 0 ]; then
        exit 1
    fi
}

main "$@"
