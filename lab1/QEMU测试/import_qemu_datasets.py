#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Import Chapter 3 QEMU ANN datasets into PostgreSQL/pgvector tables."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from pathlib import Path
from typing import Iterable

import h5py
import psycopg2
from psycopg2 import sql
from psycopg2.extras import execute_values

from qemu_sql_templates import DATASETS, DatasetSpec, parse_dataset_list


LOGGER = logging.getLogger("import_qemu_datasets")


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
        description="Import NYTimes/SIFT1M/GloVe1M/DEEP1M/GIST1M HDF5 train vectors into pgvector."
    )
    parser.add_argument(
        "--data-dir",
        default=default_data_dir(),
        help="Directory containing ANN-Benchmarks HDF5 files. Defaults to ANN_DATA_DIR or relative ./data.",
    )
    parser.add_argument("--datasets", default="all", help="Comma/space separated dataset names, or all.")
    parser.add_argument("--host", default=os.environ.get("PGHOST", "127.0.0.1"))
    parser.add_argument("--port", default=os.environ.get("PGPORT", "5432"))
    parser.add_argument("--dbname", default=os.environ.get("PGDATABASE", "lab1"))
    parser.add_argument("--user", default=os.environ.get("PGUSER", "postgres"))
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--drop-existing", action="store_true", help="Drop target table before importing.")
    parser.add_argument("--truncate", action="store_true", help="Truncate target table and restart identity before importing.")
    parser.add_argument("--analyze", action="store_true", help="Run ANALYZE after each import.")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum rows per dataset; 0 means full train set.")
    parser.add_argument("--statement-timeout-ms", type=int, default=0)
    parser.add_argument("--query-output-dir", default="sql/search", help="Directory for exported query CSV files.")
    parser.add_argument("--query-limit", type=int, default=1000)
    parser.add_argument("--no-query-csv", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print planned work without touching the database.")
    return parser.parse_args()


def connect(args: argparse.Namespace):
    params = {
        "host": args.host,
        "port": str(args.port),
        "dbname": args.dbname,
        "user": args.user,
    }
    password = os.environ.get("PGPASSWORD")
    if password:
        params["password"] = password
    conn = psycopg2.connect(**params)
    conn.autocommit = False
    return conn


def vector_literal(values: Iterable[float]) -> str:
    return "[" + ",".join(str(float(value)) for value in values) + "]"


def ensure_table(conn, spec: DatasetSpec, args: argparse.Namespace) -> None:
    with conn.cursor() as cur:
        if args.statement_timeout_ms:
            cur.execute("SET statement_timeout = %s;", (args.statement_timeout_ms,))
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        if args.drop_existing:
            cur.execute(sql.SQL("DROP TABLE IF EXISTS {} CASCADE;").format(sql.Identifier(spec.table)))
        cur.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {} (
                    id SERIAL PRIMARY KEY,
                    value VECTOR({})
                );
                """
            ).format(sql.Identifier(spec.table), sql.Literal(spec.dim))
        )
        if args.truncate:
            cur.execute(sql.SQL("TRUNCATE TABLE {} RESTART IDENTITY;").format(sql.Identifier(spec.table)))
    conn.commit()


def insert_batch(conn, table: str, rows: list[tuple[str]], page_size: int) -> None:
    with conn.cursor() as cur:
        query = sql.SQL("INSERT INTO {} (value) VALUES %s").format(sql.Identifier(table))
        execute_values(cur, query.as_string(conn), rows, template="(%s::vector)", page_size=page_size)
    conn.commit()


def import_train(conn, h5_file: h5py.File, spec: DatasetSpec, args: argparse.Namespace) -> int:
    if "train" not in h5_file:
        raise KeyError(f"{spec.hdf5_file} has no 'train' dataset")
    train = h5_file["train"]
    if len(train.shape) != 2 or train.shape[1] != spec.dim:
        raise ValueError(f"{spec.hdf5_file}: train shape {train.shape} does not match VECTOR({spec.dim})")

    total = train.shape[0]
    if args.limit > 0:
        total = min(total, args.limit)

    LOGGER.info("Importing %s rows into %s", total, spec.table)
    imported = 0
    for start in range(0, total, args.batch_size):
        stop = min(start + args.batch_size, total)
        rows = [(vector_literal(vec),) for vec in train[start:stop]]
        insert_batch(conn, spec.table, rows, args.batch_size)
        imported = stop
        LOGGER.info("%s: %s/%s rows", spec.name, imported, total)

    with conn.cursor() as cur:
        if args.analyze:
            cur.execute(sql.SQL("ANALYZE {};").format(sql.Identifier(spec.table)))
        cur.execute(sql.SQL("SELECT count(*) FROM {};").format(sql.Identifier(spec.table)))
        count = int(cur.fetchone()[0])
        cur.execute(sql.SQL("SELECT vector_dims(value) FROM {} LIMIT 1;").format(sql.Identifier(spec.table)))
        dims_row = cur.fetchone()
    conn.commit()

    dims = int(dims_row[0]) if dims_row else 0
    LOGGER.info("%s validation: count=%s, dims=%s", spec.table, count, dims)
    if dims != spec.dim:
        raise ValueError(f"{spec.table}: vector_dims(value) returned {dims}, expected {spec.dim}")
    return imported


def export_query_csv(h5_file: h5py.File, spec: DatasetSpec, output_dir: Path, query_limit: int) -> Path | None:
    if "test" not in h5_file:
        LOGGER.warning("%s has no 'test' dataset; query CSV skipped", spec.hdf5_file)
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / spec.hdf5_file.replace(".hdf5", ".csv")
    test = h5_file["test"]
    total = test.shape[0] if query_limit <= 0 else min(test.shape[0], query_limit)
    with output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["value"])
        for vec in test[:total]:
            writer.writerow([vector_literal(vec)])
    LOGGER.info("Exported %s query vectors to %s", total, output_file)
    return output_file


def run() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    args = parse_args()

    try:
        selected = parse_dataset_list(args.datasets)
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 2

    data_dir = resolve_data_dir(args.data_dir)
    LOGGER.info("Selected datasets: %s", ", ".join(selected))
    LOGGER.info("Data directory: %s", data_dir)
    for name in selected:
        spec = DATASETS[name]
        LOGGER.info("%s -> %s (%s)", name, spec.table, data_dir / spec.hdf5_file)

    if args.dry_run:
        return 0

    conn = connect(args)
    try:
        for name in selected:
            spec = DATASETS[name]
            hdf5_path = data_dir / spec.hdf5_file
            if not hdf5_path.exists():
                raise FileNotFoundError(f"Missing HDF5 file: {hdf5_path}")
            with h5py.File(hdf5_path, "r") as h5_file:
                ensure_table(conn, spec, args)
                import_train(conn, h5_file, spec, args)
                if not args.no_query_csv:
                    export_query_csv(h5_file, spec, Path(args.query_output_dir), args.query_limit)
    finally:
        conn.close()

    LOGGER.info("QEMU dataset import completed.")
    return 0


if __name__ == "__main__":
    sys.exit(run())
