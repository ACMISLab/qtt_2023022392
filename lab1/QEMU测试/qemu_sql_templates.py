#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SQL templates and dataset metadata for Chapter 3 QEMU experiments."""

from __future__ import annotations

from dataclasses import dataclass


HNSW_EF_CONSTRUCTION = 40
IVFFLAT_DEFAULT_PROBES = 20


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    hdf5_file: str
    table: str
    dim: int
    expected_rows: int | None
    clusters: int


DATASETS: dict[str, DatasetSpec] = {
    "NYTimes": DatasetSpec("NYTimes", "nytimes-256-angular.hdf5", "nytimes_256_angular", 256, 290_000, 538),
    "SIFT1M": DatasetSpec("SIFT1M", "sift-128-euclidean.hdf5", "sift_128_euclidean", 128, 1_000_000, 1000),
    "GloVe1M": DatasetSpec("GloVe1M", "glove-200-angular.hdf5", "glove_200_angular", 200, 1_180_000, 1000),
    "DEEP1M": DatasetSpec("DEEP1M", "deep-image-96-angular.hdf5", "deep_image_96_angular", 96, 1_000_000, 1000),
    "GIST1M": DatasetSpec("GIST1M", "gist-960-euclidean.hdf5", "gist_960_euclidean", 960, 300_000, 548),
}


DATASET_ALIASES = {
    "SIFT": "SIFT1M",
    "GIST": "GIST1M",
    "GloVe": "GloVe1M",
    "Glove1M": "GloVe1M",
    "glove1m": "GloVe1M",
    "DEEP": "DEEP1M",
    "all": "all",
}


ARCH_LABELS = {
    "x86": "x86",
    "arm": "ARM",
    "rv": "RISC-V",
    "riscv": "RISC-V",
}


ARCH_SSH_PORTS = {
    "x86": 51011,
    "arm": 51012,
    "rv": 51013,
}


ARCH_PG_PORTS = {
    "x86": 51001,
    "arm": 51002,
    "rv": 51003,
}


VECTOR_OPTFLAGS = {
    "x86": "-mavx2",
    "arm": "-march=armv8-a+simd",
    "rv": "-march=rv64gcv",
}


SCALAR_OPTFLAGS = {
    "x86": "",
    "arm": "",
    "rv": "",
}


INIT_INDEX_SQL = """DROP INDEX IF EXISTS {table}_feature_hnsw_idx;
DROP INDEX IF EXISTS {table}_feature_ivfflat_idx;
"""


HNSW_INDEX_SQL = """BEGIN;
SET max_parallel_maintenance_workers = {concurrent};
CREATE INDEX {table}_feature_hnsw_idx
ON {table} USING hnsw (value vector_l2_ops)
WITH (ef_construction = {ef_construction});
COMMIT;
"""


IVFFLAT_INDEX_SQL = """BEGIN;
SET max_parallel_maintenance_workers = {concurrent};
CREATE INDEX {table}_feature_ivfflat_idx
ON {table} USING ivfflat (value vector_l2_ops)
WITH (lists = {clusters});
COMMIT;
"""


def normalize_dataset_name(name: str) -> str:
    value = DATASET_ALIASES.get(name.strip(), name.strip())
    if value == "all":
        return value
    if value not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {', '.join(DATASETS)}")
    return value


def parse_dataset_list(raw: str) -> list[str]:
    names: list[str] = []
    for part in raw.replace(";", ",").replace(" ", ",").split(","):
        if not part.strip():
            continue
        name = normalize_dataset_name(part)
        if name == "all":
            return list(DATASETS)
        names.append(name)
    if not names:
        raise ValueError("No datasets selected")
    return names


def parse_arch_list(raw: str) -> list[str]:
    arches: list[str] = []
    for part in raw.replace(";", ",").replace(" ", ",").split(","):
        if not part.strip():
            continue
        arch = part.strip()
        if arch == "all":
            return ["x86", "arm", "rv"]
        if arch not in ARCH_SSH_PORTS:
            raise ValueError(f"Unknown arch '{arch}'. Available: x86, arm, rv, all")
        arches.append(arch)
    if not arches:
        raise ValueError("No architectures selected")
    return arches


def parse_index_list(raw: str) -> list[str]:
    indexes: list[str] = []
    for part in raw.replace(";", ",").replace(" ", ",").split(","):
        if not part.strip():
            continue
        index_type = part.strip().lower()
        if index_type not in {"hnsw", "ivfflat"}:
            raise ValueError(f"Unknown index type '{part}'. Available: hnsw, ivfflat")
        indexes.append(index_type)
    if not indexes:
        raise ValueError("No index types selected")
    return indexes


def init_sql(table: str) -> str:
    return INIT_INDEX_SQL.format(table=table)


def index_sql(dataset: str, index_type: str, concurrent: int = 0) -> str:
    spec = DATASETS[normalize_dataset_name(dataset)]
    if index_type == "hnsw":
        return HNSW_INDEX_SQL.format(
            table=spec.table,
            concurrent=concurrent,
            ef_construction=HNSW_EF_CONSTRUCTION,
        )
    if index_type == "ivfflat":
        return IVFFLAT_INDEX_SQL.format(
            table=spec.table,
            concurrent=concurrent,
            clusters=spec.clusters,
        )
    raise ValueError(f"Unknown index type: {index_type}")


def smoke_create_sql(table: str = "qemu_smoke_128_vec", rows: int = 1000, dim: int = 128) -> str:
    return f"""CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS {table} CASCADE;
CREATE TABLE {table} (id serial PRIMARY KEY, value vector({dim}));
INSERT INTO {table} (value)
SELECT ('[' || string_agg(((g + d)::float4 / 1000.0)::text, ',' ORDER BY d) || ']')::vector
FROM generate_series(1, {rows}) AS s(g)
CROSS JOIN generate_series(0, {dim - 1}) AS dims(d)
GROUP BY g
ORDER BY g;
ANALYZE {table};
"""


def smoke_index_sql(index_type: str, table: str = "qemu_smoke_128_vec", concurrent: int = 0) -> str:
    if index_type == "hnsw":
        return f"""DROP INDEX IF EXISTS {table}_feature_hnsw_idx;
DROP INDEX IF EXISTS {table}_feature_ivfflat_idx;
BEGIN;
SET max_parallel_maintenance_workers = {concurrent};
CREATE INDEX {table}_feature_hnsw_idx
ON {table} USING hnsw (value vector_l2_ops)
WITH (ef_construction = {HNSW_EF_CONSTRUCTION});
COMMIT;
"""
    if index_type == "ivfflat":
        return f"""DROP INDEX IF EXISTS {table}_feature_hnsw_idx;
DROP INDEX IF EXISTS {table}_feature_ivfflat_idx;
BEGIN;
SET max_parallel_maintenance_workers = {concurrent};
CREATE INDEX {table}_feature_ivfflat_idx
ON {table} USING ivfflat (value vector_l2_ops)
WITH (lists = 10);
COMMIT;
"""
    raise ValueError(f"Unknown index type: {index_type}")
