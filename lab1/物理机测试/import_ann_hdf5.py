#!/usr/bin/env python3
"""Import ANN-Benchmarks HDF5 datasets into PostgreSQL/pgvector.

The script mirrors the table names used by sql_templates.py and can also
export query vectors as CSV files for search_test.py.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import psycopg2
from psycopg2 import sql
from psycopg2.extras import execute_values


LOGGER = logging.getLogger("import_ann_hdf5")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    filename: str
    table_name: str
    dim: int
    max_train_rows: int | None = None


DATASETS: dict[str, DatasetSpec] = {
    "NYTimes": DatasetSpec("NYTimes", "nytimes-256-angular.hdf5", "nytimes_256_angular", 256),
    "SIFT1M": DatasetSpec("SIFT1M", "sift-128-euclidean.hdf5", "sift_128_euclidean", 128),
    "GloVe1M": DatasetSpec("GloVe1M", "glove-200-angular.hdf5", "glove_200_angular", 200),
    "DEEP1M": DatasetSpec("DEEP1M", "deep-image-96-angular.hdf5", "deep_image_96_angular", 96, 1_000_000),
    "GIST1M": DatasetSpec("GIST1M", "gist-960-euclidean.hdf5", "gist_960_euclidean", 960, 300_000),
}

DATASET_ALIASES = {
    "Glove1M": "GloVe1M",
    "glove1m": "GloVe1M",
    "all": "all",
}


DEFAULT_DATA_DIR = "data"


def default_data_dir() -> str:
    return os.environ.get("ANN_DATA_DIR", DEFAULT_DATA_DIR)


def resolve_data_dir(data_dir) -> Path:
    path = Path(data_dir).expanduser()
    if path.is_absolute():
        return path

    cwd_candidate = Path.cwd() / path
    if cwd_candidate.is_dir():
        return cwd_candidate

    for parent in Path(__file__).resolve().parents:
        candidate = parent / path
        if candidate.is_dir():
            return candidate

    return cwd_candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import ANN-Benchmarks HDF5 train vectors into pgvector tables."
    )
    parser.add_argument(
        "--data-dir",
        default=default_data_dir(),
        help="Directory containing ANN-Benchmarks .hdf5 files. Defaults to ANN_DATA_DIR or relative ./data.",
    )
    parser.add_argument(
        "--datasets",
        default="NYTimes,SIFT1M,GloVe1M,DEEP1M,GIST1M",
        help="Comma-separated dataset names, or 'all'.",
    )
    parser.add_argument("--host", default=os.environ.get("PGHOST", "127.0.0.1"))
    parser.add_argument("--port", default=os.environ.get("PGPORT", "5432"))
    parser.add_argument("--dbname", default=os.environ.get("PGDATABASE", "lab1"))
    parser.add_argument("--user", default=os.environ.get("PGUSER", "postgres"))
    parser.add_argument(
        "--password",
        default=os.environ.get("PGPASSWORD"),
        help="Database password. Prefer PGPASSWORD instead of passing it on the command line.",
    )
    parser.add_argument("--batch-size", type=int, default=1_000)
    parser.add_argument("--statement-timeout-ms", type=int, default=0)
    parser.add_argument("--drop-existing", action="store_true", help="Drop target table before importing.")
    parser.add_argument("--truncate", action="store_true", help="Truncate target table before importing.")
    parser.add_argument("--analyze", action="store_true", help="Run ANALYZE after each dataset import.")
    parser.add_argument(
        "--query-output-dir",
        default=os.environ.get("QUERY_OUTPUT_DIR", "sql/search"),
        help="Directory for query CSV files used by search_test.py.",
    )
    parser.add_argument(
        "--query-limit",
        type=int,
        default=1_000,
        help="Maximum number of query vectors to export from the HDF5 'test' key.",
    )
    parser.add_argument("--no-query-csv", action="store_true", help="Do not export query CSV files.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned work without changing the database.")
    return parser.parse_args()


def normalize_dataset_names(raw_names: str) -> list[str]:
    names: list[str] = []
    for raw_name in raw_names.replace(";", ",").split(","):
        name = raw_name.strip()
        if not name:
            continue
        name = DATASET_ALIASES.get(name, name)
        if name == "all":
            return list(DATASETS.keys())
        if name not in DATASETS:
            raise ValueError(f"Unknown dataset '{raw_name}'. Available: {', '.join(DATASETS)}")
        names.append(name)
    if not names:
        raise ValueError("No dataset selected.")
    return names


def connect(args: argparse.Namespace):
    params = {
        "host": args.host,
        "port": args.port,
        "dbname": args.dbname,
        "user": args.user,
    }
    if args.password:
        params["password"] = args.password
    conn = psycopg2.connect(**params)
    conn.autocommit = False
    return conn


def ensure_database_objects(conn, spec: DatasetSpec, args: argparse.Namespace) -> None:
    with conn.cursor() as cur:
        if args.statement_timeout_ms:
            cur.execute("SET statement_timeout = %s;", (args.statement_timeout_ms,))
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        if args.drop_existing:
            cur.execute(sql.SQL("DROP TABLE IF EXISTS {} CASCADE;").format(sql.Identifier(spec.table_name)))
        cur.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {} (
                    id SERIAL PRIMARY KEY,
                    value VECTOR({})
                );
                """
            ).format(sql.Identifier(spec.table_name), sql.Literal(spec.dim))
        )
        if args.truncate:
            cur.execute(sql.SQL("TRUNCATE TABLE {} RESTART IDENTITY;").format(sql.Identifier(spec.table_name)))
    conn.commit()


def vector_literal(vec: Iterable[float]) -> str:
    return "[" + ",".join(str(float(value)) for value in vec) + "]"


def insert_batch(conn, table_name: str, rows: list[tuple[str]], page_size: int) -> None:
    with conn.cursor() as cur:
        query = sql.SQL("INSERT INTO {} (value) VALUES %s").format(sql.Identifier(table_name))
        execute_values(cur, query.as_string(conn), rows, template="(%s::vector)", page_size=page_size)
    conn.commit()


def import_train_vectors(conn, h5_file: h5py.File, spec: DatasetSpec, args: argparse.Namespace) -> int:
    train = h5_file["train"]
    if len(train.shape) != 2 or train.shape[1] != spec.dim:
        raise ValueError(f"{spec.filename}: train shape {train.shape} does not match expected dimension {spec.dim}")

    total_rows = train.shape[0]
    if spec.max_train_rows is not None:
        total_rows = min(total_rows, spec.max_train_rows)

    LOGGER.info("Importing %s -> %s (%s rows)", spec.filename, spec.table_name, total_rows)
    imported = 0
    for start in range(0, total_rows, args.batch_size):
        stop = min(start + args.batch_size, total_rows)
        rows = [(vector_literal(vec),) for vec in train[start:stop]]
        insert_batch(conn, spec.table_name, rows, args.batch_size)
        imported = stop
        LOGGER.info("%s: imported %s/%s rows", spec.name, imported, total_rows)

    if args.analyze:
        with conn.cursor() as cur:
            cur.execute(sql.SQL("ANALYZE {};").format(sql.Identifier(spec.table_name)))
        conn.commit()

    return imported


def export_query_csv(h5_file: h5py.File, spec: DatasetSpec, output_dir: Path, query_limit: int) -> Path | None:
    if "test" not in h5_file:
        LOGGER.warning("%s has no 'test' key; query CSV skipped", spec.filename)
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / spec.filename.replace(".hdf5", ".csv")
    test = h5_file["test"]
    total_rows = min(test.shape[0], query_limit) if query_limit > 0 else test.shape[0]

    with output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["value"])
        for vec in test[:total_rows]:
            writer.writerow([vector_literal(vec)])

    LOGGER.info("Exported %s query vectors to %s", total_rows, output_file)
    return output_file


def run() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    args = parse_args()

    try:
        selected = normalize_dataset_names(args.datasets)
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 2

    data_dir = resolve_data_dir(args.data_dir)
    query_output_dir = Path(args.query_output_dir)

    LOGGER.info("Selected datasets: %s", ", ".join(selected))
    LOGGER.info("Data directory: %s", data_dir)
    if args.dry_run:
        for name in selected:
            spec = DATASETS[name]
            LOGGER.info("Would import %s from %s into table %s", name, data_dir / spec.filename, spec.table_name)
        return 0

    conn = connect(args)
    try:
        for name in selected:
            spec = DATASETS[name]
            hdf5_path = data_dir / spec.filename
            if not hdf5_path.exists():
                raise FileNotFoundError(f"Missing HDF5 file: {hdf5_path}")
            with h5py.File(hdf5_path, "r") as h5_file:
                ensure_database_objects(conn, spec, args)
                import_train_vectors(conn, h5_file, spec, args)
                if not args.no_query_csv:
                    export_query_csv(h5_file, spec, query_output_dir, args.query_limit)
    finally:
        conn.close()

    LOGGER.info("Import completed.")
    return 0


if __name__ == "__main__":
    sys.exit(run())
