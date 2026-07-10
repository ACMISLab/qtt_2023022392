#!/usr/bin/env bash
set -euo pipefail

# Minimal runner for the physical-machine data used by lab1/第三章内容.md.
# Scope: SIFT/SIFT1M only. This intentionally avoids the full 4-dataset runs.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

MACHINE_NAME="${MACHINE_NAME:-milkv}"
ACTION="${ACTION:-check}"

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

DATASET="${DATASET:-SIFT}"
TOP_K="${TOP_K:-100}"
EXECUTION_TIME="${EXECUTION_TIME:-60}"
HNSW_CONCURRENCY="${HNSW_CONCURRENCY:-1}"
IVFFLAT_CONCURRENCY="${IVFFLAT_CONCURRENCY:-1}"
QUERY_RUNS="${QUERY_RUNS:-5}"
INDEX_RUNS="${INDEX_RUNS:-5}"
RESULT_ROOT="${RESULT_ROOT:-${SCRIPT_DIR}/chapter3_physical_sift_$(date +%Y%m%d_%H%M%S)}"
ALLOW_MISSING_INDEX="${ALLOW_MISSING_INDEX:-0}"
ANNOTATE_SYMBOL="${ANNOTATE_SYMBOL:-vector_l2_squared_distance}"

get_perf_stat_args() {
    case "${PERF_STAT_G_MODE}" in
        enable) echo "--support_perf_stat_g" ;;
        disable) echo "--no_support_perf_stat_g" ;;
        auto|*) echo "" ;;
    esac
}

ensure_postgres() {
    if su "${PG_USER}" -c "${PG_DIR}/bin/pg_isready -p ${PG_PORT} -d ${DB_NAME}" >/dev/null 2>&1; then
        return
    fi

    echo "PostgreSQL is not running, starting it..."
    (cd "${PG_DIR}" && su "${PG_USER}" -c "./bin/pg_ctl -D ${PG_DATA} -l ${PG_LOG} start")
    sleep 20
    su "${PG_USER}" -c "${PG_DIR}/bin/pg_isready -p ${PG_PORT} -d ${DB_NAME}" >/dev/null
}

setup_cgroup() {
    bash "${SCRIPT_DIR}/setup_pg_cgroup.sh" -m "${MEMORY_LIMIT}" -p "${CPU_LIST}" -u "${PG_USER}" -g "${CGROUP_NAME}"
}

check_env() {
    echo "=== Chapter 3 physical SIFT environment check ==="
    echo "ACTION=${ACTION}"
    echo "DATASET=${DATASET}"
    echo "DB_NAME=${DB_NAME}"
    echo "PG_DIR=${PG_DIR}"
    echo "TOP_K=${TOP_K}"
    echo "EXECUTION_TIME=${EXECUTION_TIME}"
    echo "HNSW_CONCURRENCY=${HNSW_CONCURRENCY}"
    echo "IVFFLAT_CONCURRENCY=${IVFFLAT_CONCURRENCY}"
    echo "RESULT_ROOT=${RESULT_ROOT}"

    ensure_postgres

    "${PG_DIR}/bin/psql" -U "${PG_USER}" -p "${PG_PORT}" -d "${DB_NAME}" -Atc "
SELECT 'vector_ext=' || extversion FROM pg_extension WHERE extname = 'vector';
SELECT 'sift_vec_rows=' || count(*) FROM sift_128_euclidean_vec;
SELECT 'sift_indexes=' || coalesce(string_agg(indexname || ':' || indexdef, E'\n'), '')
FROM pg_indexes
WHERE tablename = 'sift_128_euclidean_vec';
"

    echo "Expected query SQL shape:"
    echo "SELECT id FROM sift_128_euclidean_vec ORDER BY value <-> \$1 LIMIT ${TOP_K}"
}

check_index_available() {
    local index_type="$1"
    local found

    found="$("${PG_DIR}/bin/psql" -U "${PG_USER}" -p "${PG_PORT}" -d "${DB_NAME}" -Atc "
SELECT count(*)
FROM pg_class idx
JOIN pg_index i ON i.indexrelid = idx.oid
JOIN pg_class tbl ON tbl.oid = i.indrelid
JOIN pg_am am ON am.oid = idx.relam
JOIN pg_opclass opc ON opc.oid = i.indclass[0]
WHERE tbl.relname = 'sift_128_euclidean_vec'
  AND am.amname = '${index_type}'
  AND opc.opcname = 'vector_l2_ops';
")"

    if [ "${found}" != "0" ]; then
        return 0
    fi

    if [ "${ALLOW_MISSING_INDEX}" = "1" ]; then
        echo "Warning: ${index_type} index is missing, but ALLOW_MISSING_INDEX=1."
        return 0
    fi

    echo "Missing ${index_type} vector_l2_ops index on sift_128_euclidean_vec." >&2
    echo "Build it first or use ACTION=refresh_and_query / ACTION=table35_minimal." >&2
    return 1
}

run_query_case() {
    local index_type="$1"
    local concurrency="$2"
    local mode="$3"
    local result_dir="${RESULT_ROOT}/query_${mode}_${DATASET}_${index_type}_c${concurrency}"
    local perf_stat_args
    perf_stat_args="$(get_perf_stat_args)"

    check_index_available "${index_type}"

    mkdir -p "${result_dir}"

    local cmd=(
        "${PYTHON_BIN}" "${SCRIPT_DIR}/search_test.py"
        --cgroup_name "${CGROUP_NAME}"
        --pg_user "${PG_USER}"
        --pg_port "${PG_PORT}"
        --db_name "${DB_NAME}"
        --result_dir "${result_dir}"
        --pg_dir "${PG_DIR}"
        --concurrency "${concurrency}"
        --index_types "${index_type}"
        --execution_time "${EXECUTION_TIME}"
        --top_k "${TOP_K}"
        --arch riscv
        --dataset "${DATASET}"
        --num_runs "${QUERY_RUNS}"
        --disable_smem
        --disable_mpstat
        --machine_name "${MACHINE_NAME}"
        --aggregate_csv "${RESULT_ROOT}/aggregate_results.csv"
    )

    case "${mode}" in
        normal) cmd+=(--disable_perf_record --disable_perf_stat) ;;
        perf_record) cmd+=(--enable_perf_record --disable_perf_stat) ;;
        perf_stat) cmd+=(--disable_perf_record --enable_perf_stat) ;;
        *) echo "Unknown query mode: ${mode}" >&2; return 2 ;;
    esac

    if [ -n "${perf_stat_args}" ]; then
        cmd+=("${perf_stat_args}")
    fi

    echo "=== Query: ${DATASET} ${index_type} c${concurrency} ${mode} ==="
    echo "${cmd[*]}"
    "${cmd[@]}"
}

build_index_case() {
    local index_type="$1"
    local mode="$2"
    local result_base="${RESULT_ROOT}/index_${mode}_${DATASET}_${index_type}"
    local perf_stat_args
    perf_stat_args="$(get_perf_stat_args)"

    local cmd=(
        "${PYTHON_BIN}" "${SCRIPT_DIR}/index_build_test.py" "${DATASET}"
        --pg_user "${PG_USER}"
        --pg_port "${PG_PORT}"
        --db_name "${DB_NAME}"
        --pg_dir "${PG_DIR}"
        --concurrent 0
        --index_type "${index_type}"
        --runs "${INDEX_RUNS}"
        --arch riscv
    )

    case "${mode}" in
        normal) ;;
        perf_record) cmd+=(--perf_record) ;;
        perf_stat) cmd+=(--perf_stat) ;;
        *) echo "Unknown index mode: ${mode}" >&2; return 2 ;;
    esac

    if [ -n "${perf_stat_args}" ]; then
        cmd+=("${perf_stat_args}")
    fi

    mkdir -p "${result_base}"
    echo "=== Index build: ${DATASET} ${index_type} ${mode} ==="
    echo "END2END_RESULTS_DIR=${result_base}"
    echo "${cmd[*]}"
    END2END_RESULTS_DIR="${result_base}" "${cmd[@]}"
}

aggregate_results() {
    mkdir -p "${RESULT_ROOT}"
    local cmd=(
        "${PYTHON_BIN}" "${SCRIPT_DIR}/aggregate_chapter3_physical.py"
        --input "${RESULT_ROOT}"
        --output-dir "${RESULT_ROOT}"
    )

    echo "=== Aggregate Chapter 3 physical results ==="
    echo "${cmd[*]}"
    "${cmd[@]}"
}

query_both() {
    mkdir -p "${RESULT_ROOT}"
    run_query_case hnsw "${HNSW_CONCURRENCY}" normal
    run_query_case hnsw "${HNSW_CONCURRENCY}" perf_record
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" normal
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" perf_record
    aggregate_results
}

query_qps() {
    mkdir -p "${RESULT_ROOT}"
    run_query_case hnsw "${HNSW_CONCURRENCY}" normal
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" normal
    aggregate_results
}

query_ivfflat_all() {
    mkdir -p "${RESULT_ROOT}"
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" normal
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" perf_record
    aggregate_results
}

smoke_ivfflat() {
    mkdir -p "${RESULT_ROOT}"
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" normal
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" perf_record
    aggregate_results
}

annotate_perf_records() {
    local annotate_dir="${RESULT_ROOT}/annotate_${ANNOTATE_SYMBOL}"
    mkdir -p "${annotate_dir}"

    local found=0
    while IFS= read -r data_file; do
        case "${data_file}" in
            *"/index_perf_record_"*)
                ;;
            *)
                continue
                ;;
        esac
        found=1
        local base
        base="$(basename "${data_file}" .data)"
        local annotate_file="${annotate_dir}/${base}.${ANNOTATE_SYMBOL}.annotate.txt"
        local report_file="${annotate_dir}/${base}.${ANNOTATE_SYMBOL}.report.txt"

        echo "=== Annotate ${ANNOTATE_SYMBOL}: ${data_file} ==="
        sudo perf annotate -i "${data_file}" --stdio --symbol="${ANNOTATE_SYMBOL}" > "${annotate_file}" || true
        sudo perf report -i "${data_file}" --stdio --symbol-filter="${ANNOTATE_SYMBOL}" > "${report_file}" || true
    done < <(find "${RESULT_ROOT}" -type f -name "*.data" | sort)

    if [ "${found}" = "0" ]; then
        echo "No perf .data files found under ${RESULT_ROOT}; skip annotate." >&2
    fi
}

chapter3_all() {
    mkdir -p "${RESULT_ROOT}"

    build_index_case hnsw perf_record
    annotate_perf_records
    run_query_case hnsw "${HNSW_CONCURRENCY}" normal
    run_query_case hnsw "${HNSW_CONCURRENCY}" perf_record

    build_index_case ivfflat perf_record
    annotate_perf_records
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" normal
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" perf_record

    annotate_perf_records
    aggregate_results
}

table35_minimal() {
    mkdir -p "${RESULT_ROOT}"
    run_query_case hnsw "${HNSW_CONCURRENCY}" normal
    run_query_case hnsw "${HNSW_CONCURRENCY}" perf_record

    build_index_case ivfflat perf_record
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" normal
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" perf_record
    aggregate_results
}

refresh_and_query() {
    mkdir -p "${RESULT_ROOT}"
    build_index_case hnsw perf_record
    run_query_case hnsw "${HNSW_CONCURRENCY}" normal
    run_query_case hnsw "${HNSW_CONCURRENCY}" perf_record

    build_index_case ivfflat perf_record
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" normal
    run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" perf_record
    aggregate_results
}

main() {
    check_env

    if [ "${ACTION}" = "check" ]; then
        exit 0
    fi

    setup_cgroup

    case "${ACTION}" in
        query_both) query_both ;;
        query_qps) query_qps ;;
        chapter3_all) chapter3_all ;;
        annotate) annotate_perf_records ;;
        table35_minimal) table35_minimal ;;
        refresh_and_query) refresh_and_query ;;
        index_hnsw_record) build_index_case hnsw perf_record ;;
        index_ivfflat_record) build_index_case ivfflat perf_record ;;
        query_hnsw_record) run_query_case hnsw "${HNSW_CONCURRENCY}" perf_record ;;
        query_ivfflat_record) run_query_case ivfflat "${IVFFLAT_CONCURRENCY}" perf_record ;;
        query_ivfflat_all) query_ivfflat_all ;;
        smoke_ivfflat) smoke_ivfflat ;;
        aggregate) aggregate_results ;;
        *)
            echo "Unknown ACTION=${ACTION}" >&2
            echo "Supported: check, query_both, query_qps, chapter3_all, annotate, table35_minimal, refresh_and_query, index_hnsw_record, index_ivfflat_record, query_hnsw_record, query_ivfflat_record, query_ivfflat_all, smoke_ivfflat, aggregate" >&2
            exit 2
            ;;
    esac
}

main "$@"
