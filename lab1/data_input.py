#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Import ANN HDF5 datasets into PostgreSQL/pgvector.

The defaults are tuned for the Chapter 3 physical-machine reproduction:
SIFT1M -> sift_128_euclidean_vec on the copied PostgreSQL instance.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import psycopg2
from psycopg2 import sql
from psycopg2.extras import execute_values


DATASETS = {
    "SIFT": {
        "file": "sift-128-euclidean.hdf5",
        "table": "sift_128_euclidean_vec",
        "expected_dim": 128,
        "expected_rows": 1_000_000,
    },
    "NYTimes": {
        "file": "nytimes-256-angular.hdf5",
        "table": "nytimes_256_angular_vec",
        "expected_dim": 256,
        "expected_rows": None,
    },
    "GIST": {
        "file": "gist-960-euclidean.hdf5",
        "table": "gist_960_euclidean_vec",
        "expected_dim": 960,
        "expected_rows": None,
    },
    "COCO": {
        "file": "coco-i2i-512-angular.hdf5",
        "table": "coco_i2i_512_angular_vec",
        "expected_dim": 512,
        "expected_rows": None,
    },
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


@dataclass
class ImportConfig:
    data_dir: Path
    dataset: str
    table: str
    db_name: str
    user: str
    port: int
    host: Optional[str]
    batch_size: int
    reset_table: bool
    analyze: bool

    @property
    def dataset_info(self) -> dict:
        return DATASETS[self.dataset]

    @property
    def file_path(self) -> Path:
        return self.data_dir / self.dataset_info["file"]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("data_input.log", encoding="utf-8"),
        ],
    )


def parse_args() -> ImportConfig:
    parser = argparse.ArgumentParser(
        description="Import HDF5 train vectors into PostgreSQL/pgvector."
    )
    parser.add_argument(
        "--data-dir",
        default=default_data_dir(),
        help="Directory containing ANN HDF5 files. Defaults to ANN_DATA_DIR or relative ./data.",
    )
    parser.add_argument(
        "--dataset",
        default="SIFT",
        choices=sorted(DATASETS),
        help="Dataset to import. Chapter 3 physical reproduction uses SIFT.",
    )
    parser.add_argument(
        "--table",
        default=None,
        help="Target table name. Defaults to the dataset-specific *_vec table.",
    )
    parser.add_argument("--db-name", default="lab3", help="Database name.")
    parser.add_argument("--user", default="qtt", help="PostgreSQL user.")
    parser.add_argument("--port", type=int, default=5433, help="PostgreSQL port.")
    parser.add_argument(
        "--host",
        default=None,
        help="PostgreSQL host. Omit to use the local socket/pg_hba configuration.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Rows per INSERT batch.",
    )
    parser.add_argument(
        "--reset-table",
        action="store_true",
        help="Drop and recreate the target table before import.",
    )
    parser.add_argument(
        "--no-analyze",
        action="store_true",
        help="Skip ANALYZE after import.",
    )

    args = parser.parse_args()
    info = DATASETS[args.dataset]
    table = args.table or info["table"]

    return ImportConfig(
        data_dir=resolve_data_dir(args.data_dir),
        dataset=args.dataset,
        table=table,
        db_name=args.db_name,
        user=args.user,
        port=args.port,
        host=args.host,
        batch_size=args.batch_size,
        reset_table=args.reset_table,
        analyze=not args.no_analyze,
    )


def connect(config: ImportConfig):
    conn_kwargs = {
        "dbname": config.db_name,
        "user": config.user,
        "port": config.port,
    }
    if config.host:
        conn_kwargs["host"] = config.host
    password = os.environ.get("PGPASSWORD")
    if password:
        conn_kwargs["password"] = password
    return psycopg2.connect(**conn_kwargs)


def vector_to_text(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(v):.9g}" for v in vec) + "]"


def recreate_table(conn, table: str, dim: int, reset_table: bool) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        if reset_table:
            logging.info("Dropping table if exists: %s", table)
            cur.execute(
                sql.SQL("DROP TABLE IF EXISTS {} CASCADE").format(sql.Identifier(table))
            )
        cur.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {} (
                    id SERIAL PRIMARY KEY,
                    value VECTOR({})
                )
                """
            ).format(sql.Identifier(table), sql.Literal(dim))
        )
    conn.commit()


def validate_hdf5(config: ImportConfig) -> tuple[int, int]:
    if not config.file_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {config.file_path}")

    with h5py.File(config.file_path, "r") as f:
        if "train" not in f:
            raise KeyError(f"{config.file_path} does not contain a 'train' dataset")
        train = f["train"]
        if len(train.shape) != 2:
            raise ValueError(f"train must be 2-D, got shape {train.shape}")
        rows, dim = int(train.shape[0]), int(train.shape[1])

    info = config.dataset_info
    expected_dim = info.get("expected_dim")
    expected_rows = info.get("expected_rows")

    if expected_dim is not None and dim != expected_dim:
        raise ValueError(f"{config.dataset} dimension mismatch: got {dim}, expected {expected_dim}")
    if expected_rows is not None and rows < expected_rows:
        raise ValueError(f"{config.dataset} row count too small: got {rows}, expected {expected_rows}")

    return rows, dim


def import_vectors(config: ImportConfig, rows: int, dim: int) -> None:
    expected_rows = config.dataset_info.get("expected_rows")
    target_rows = expected_rows or rows
    start_time = time.time()

    logging.info("Importing %s rows from %s into %s", target_rows, config.file_path, config.table)

    with connect(config) as conn:
        recreate_table(conn, config.table, dim, config.reset_table)
        with h5py.File(config.file_path, "r") as f:
            train = f["train"]
            inserted = 0
            with conn.cursor() as cur:
                for start in range(0, target_rows, config.batch_size):
                    end = min(start + config.batch_size, target_rows)
                    batch = np.asarray(train[start:end], dtype=np.float32)
                    values = [(vector_to_text(vec),) for vec in batch]
                    execute_values(
                        cur,
                        sql.SQL("INSERT INTO {} (value) VALUES %s").format(
                            sql.Identifier(config.table)
                        ).as_string(conn),
                        values,
                        template="(%s::vector)",
                        page_size=config.batch_size,
                    )
                    inserted += len(values)
                    if inserted % (config.batch_size * 10) == 0 or inserted == target_rows:
                        conn.commit()
                        elapsed = time.time() - start_time
                        logging.info("Inserted %s/%s rows in %.1fs", inserted, target_rows, elapsed)

        validate_table(conn, config.table, target_rows, dim)
        if config.analyze:
            logging.info("Running ANALYZE on %s", config.table)
            with conn.cursor() as cur:
                cur.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(config.table)))
            conn.commit()


def validate_table(conn, table: str, expected_rows: int, expected_dim: int) -> None:
    with conn.cursor() as cur:
        cur.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table)))
        row_count = int(cur.fetchone()[0])
        cur.execute(sql.SQL("SELECT vector_dims(value) FROM {} LIMIT 1").format(sql.Identifier(table)))
        dim_row = cur.fetchone()
        dim = int(dim_row[0]) if dim_row else 0

    if row_count != expected_rows:
        raise RuntimeError(f"Import validation failed: count={row_count}, expected={expected_rows}")
    if dim != expected_dim:
        raise RuntimeError(f"Import validation failed: dim={dim}, expected={expected_dim}")

    logging.info("Validation OK: %s rows, vector dim %s", row_count, dim)


def main() -> int:
    configure_logging()
    config = parse_args()
    logging.info("Config: %s", config)

    rows, dim = validate_hdf5(config)
    logging.info("HDF5 train shape: rows=%s, dim=%s", rows, dim)
    import_vectors(config, rows, dim)
    logging.info("Import completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
