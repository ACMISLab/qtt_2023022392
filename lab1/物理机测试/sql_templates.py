#!/usr/bin/env python
# -*- coding: utf-8 -*-

# SQL模板定义
HNSW_EF_CONSTRUCTION = 40
HNSW_EF_SEARCH = 200
IVFFLAT_DEFAULT_PROBES = 20
INIT_SQL_TEMPLATE = """-- 删除索引
DROP INDEX IF EXISTS {table_name}_feature_hnsw_idx;
DROP INDEX IF EXISTS {table_name}_feature_ivfflat_idx;
"""

HNSW_INDEX_CREATE_TEMPLATE = """BEGIN;
-- 设置索引构建时，使用指定线程数
SET max_parallel_maintenance_workers = {concurrent};

-- 在 {table_name} 表上创建 HNSW 索引
CREATE INDEX {table_name}_feature_hnsw_idx ON {table_name} USING hnsw (value vector_l2_ops) WITH (ef_construction = {ef_construction});

COMMIT;
"""

IVFFLAT_INDEX_CREATE_TEMPLATE = """BEGIN;
-- 设置索引构建时，使用指定线程数
SET max_parallel_maintenance_workers = {concurrent};

-- 在 {table_name} 表上创建 IVF-Flat 索引
CREATE INDEX {table_name}_feature_ivfflat_idx ON {table_name} USING ivfflat (value vector_l2_ops) WITH (lists = {clusters});

COMMIT;
"""

# 数据集与数据库表的映射关系
DATASET_TABLE_MAPPING = {
    "NYTimes": "nytimes_256_angular_vec",
    "SIFT": "sift_128_euclidean_vec",
    "GIST": "gist_960_euclidean_vec",
    "COCO": "coco_i2i_512_angular_vec"
}

# 数据集创建ivfflat索引时的默认簇数
DATASET_CLUSTERS_MAPPING = {
    "NYTimes": 538,
    "SIFT": 1000,
    "GIST": 100,
    "COCO": 100  
}
