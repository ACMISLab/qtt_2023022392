#!/usr/bin/env bash
set -u

PG_USER="${PG_USER:-qtt}"
PG_PORT="${PG_PORT:-5433}"
PG_DIR="${PG_DIR:-/home/qtt/worksapces/pg/pgBuild_ch3/}"
PG_DATA="${PG_DIR}/data"
PG_LOG="${PG_DIR}/logfile"
DB_NAME="${DB_NAME:-lab3}"
ARCH="${ARCH:-riscv}"

# Full lab2 end-to-end target: four datasets x two pgvector indexes.
DATASETS=(${DATASETS_OVERRIDE:-NYTimes SIFT GIST COCO})
INDEX_TYPES=(${INDEX_TYPES_OVERRIDE:-ivfflat hnsw})

# 保持原 run_all 脚本的正式次数：索引构建 5 次，查询 3 次，每次 180 秒。
INDEX_RUNS="${INDEX_RUNS:-5}"
SEARCH_RUNS="${SEARCH_RUNS:-3}"
SEARCH_TIME="${SEARCH_TIME:-180}"
CONCURRENCY_LEVELS="${CONCURRENCY_LEVELS:-1}"
TOP_K="${TOP_K:-100}"
PREPARE_VECTOR_TABLES="${PREPARE_VECTOR_TABLES:-0}"

TIMESTAMP="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_LABEL="${RUN_LABEL:-end2end}"
RUN_ROOT="${RUN_ROOT:-/home/qtt/worksapces/lab1/end2end_results_${RUN_LABEL}_${TIMESTAMP}}"
SEARCH_ROOT="${RUN_ROOT}/search"
LOG_FILE="${RUN_ROOT}/full_end2end.log"
AGGREGATE_CSV="${RUN_ROOT}/search_aggregate_results.csv"

mkdir -p "${RUN_ROOT}" "${SEARCH_ROOT}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${LOG_FILE}"
}

run_cmd() {
  log "CMD: $*"
  "$@" 2>&1 | tee -a "${LOG_FILE}"
  local rc=${PIPESTATUS[0]}
  log "RC=${rc}: $*"
  return "${rc}"
}

export PATH="${PG_DIR}/bin:${PATH}"
export END2END_RESULTS_DIR="${RUN_ROOT}"

log "Run root: ${RUN_ROOT}"
log "Datasets: ${DATASETS[*]}"
log "Index types: ${INDEX_TYPES[*]}"
log "Index runs: ${INDEX_RUNS}; search runs: ${SEARCH_RUNS}; search time: ${SEARCH_TIME}; concurrency: ${CONCURRENCY_LEVELS}; top_k: ${TOP_K}"
log "Monitoring disabled: no mpstat, no smem, no perf stat, no perf record"

prepare_or_check_vector_tables() {
  if [ "${PREPARE_VECTOR_TABLES}" = "1" ]; then
    log "Preparing vector-valued tables for vector_l2_ops"
    su "${PG_USER}" -c "${PG_DIR}/bin/psql -p ${PG_PORT} -d ${DB_NAME} -v ON_ERROR_STOP=1" <<'SQL' 2>&1 | tee -a "${LOG_FILE}"
DROP TABLE IF EXISTS nytimes_256_angular_vec;
DROP TABLE IF EXISTS sift_128_euclidean_vec;
DROP TABLE IF EXISTS gist_960_euclidean_vec;
DROP TABLE IF EXISTS coco_i2i_512_angular_vec;
CREATE TABLE nytimes_256_angular_vec AS SELECT id, value::vector(256) AS value FROM nytimes_256_angular;
CREATE TABLE sift_128_euclidean_vec AS SELECT id, value::vector(128) AS value FROM sift_128_euclidean;
CREATE TABLE gist_960_euclidean_vec AS SELECT id, value::vector(960) AS value FROM gist_960_euclidean;
CREATE TABLE coco_i2i_512_angular_vec AS SELECT id, value::vector(512) AS value FROM coco_i2i_512_angular;
SQL
  else
    log "Checking existing vector-valued *_vec tables"
  fi
  su "${PG_USER}" -c "${PG_DIR}/bin/psql -p ${PG_PORT} -d ${DB_NAME} -v ON_ERROR_STOP=1" <<'SQL' 2>&1 | tee -a "${LOG_FILE}"
SELECT 'nytimes_256_angular_vec' AS table_name, count(*) AS rows FROM nytimes_256_angular_vec;
SELECT 'sift_128_euclidean_vec' AS table_name, count(*) AS rows FROM sift_128_euclidean_vec;
SELECT 'gist_960_euclidean_vec' AS table_name, count(*) AS rows FROM gist_960_euclidean_vec;
SELECT 'coco_i2i_512_angular_vec' AS table_name, count(*) AS rows FROM coco_i2i_512_angular_vec;
SQL
}


if ! su "${PG_USER}" -c "${PG_DIR}/bin/pg_isready -p ${PG_PORT}" >/dev/null 2>&1; then
  log "PostgreSQL is not running; starting it"
  (cd "${PG_DIR}" && su "${PG_USER}" -c "./bin/pg_ctl -D ${PG_DATA} -l ${PG_LOG} start") 2>&1 | tee -a "${LOG_FILE}"
  sleep 20
fi

if ! su "${PG_USER}" -c "${PG_DIR}/bin/pg_isready -p ${PG_PORT}" >/dev/null 2>&1; then
  log "ERROR: PostgreSQL failed to start or is not accepting connections"
  exit 1
fi

prepare_or_check_vector_tables

if ! grep -q "vector_l2_ops" sql_templates.py || ! grep -q "SELECT id" search_test.py || ! grep -q "ORDER BY value <->" search_test.py; then
  log "ERROR: scripts are not configured for vector L2 (<-> / vector_l2_ops)"
  exit 2
fi

FAILED=0
COMPLETED=0
TOTAL=$((${#DATASETS[@]} * ${#INDEX_TYPES[@]} * 2))

for dataset in "${DATASETS[@]}"; do
  for index_type in "${INDEX_TYPES[@]}"; do
    log "========== ${dataset} / ${index_type}: build index =========="
    if run_cmd python3 index_build_test.py "${dataset}" \
      --pg_user "${PG_USER}" \
      --pg_port "${PG_PORT}" \
      --pg_dir "${PG_DIR}" \
      --concurrent 0 \
      --index_type "${index_type}" \
      --runs "${INDEX_RUNS}" \
      --arch "${ARCH}" \
      --no_support_perf_stat_g; then
      COMPLETED=$((COMPLETED + 1))
    else
      FAILED=$((FAILED + 1))
      log "FAILED index build: ${dataset} / ${index_type}; skip search for this pair"
      continue
    fi

    sleep 10

    result_subdir="${SEARCH_ROOT}/normal_${dataset}_${index_type}"
    mkdir -p "${result_subdir}"
    log "========== ${dataset} / ${index_type}: search =========="
    if run_cmd python3 search_test.py \
      --pg_user "${PG_USER}" \
      --pg_port "${PG_PORT}" \
      --db_name "${DB_NAME}" \
      --result_dir "${result_subdir}" \
      --pg_dir "${PG_DIR}" \
      --concurrency ${CONCURRENCY_LEVELS} \
      --index_types "${index_type}" \
      --execution_time "${SEARCH_TIME}" \
      --top_k "${TOP_K}" \
      --arch "${ARCH}" \
      --dataset "${dataset}" \
      --num_runs "${SEARCH_RUNS}" \
      --disable_perf_record \
      --disable_perf_stat \
      --disable_smem \
      --disable_mpstat \
      --machine_name "milkv" \
      --aggregate_csv "${AGGREGATE_CSV}" \
      --no_support_perf_stat_g; then
      COMPLETED=$((COMPLETED + 1))
    else
      FAILED=$((FAILED + 1))
      log "FAILED search: ${dataset} / ${index_type}"
    fi

    log "Progress: completed=${COMPLETED}/${TOTAL}, failed=${FAILED}"
    sleep 30
  done
done

log "All done. completed=${COMPLETED}/${TOTAL}, failed=${FAILED}"
log "Run root: ${RUN_ROOT}"
log "Search aggregate CSV: ${AGGREGATE_CSV}"
