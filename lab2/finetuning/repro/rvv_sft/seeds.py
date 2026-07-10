from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from rvv_sft.config import ProjectConfig
from rvv_sft.io_utils import (
    extract_function_name,
    normalize_code,
    read_json,
    read_jsonl,
    resolve_workspace_path,
    sha256_text,
    structural_fingerprint,
    write_jsonl_atomic,
)
from rvv_sft.models import SeedRecord


RAW_SUBDIRS = {"all", "simple", "complex"}


def _effective_raw_subdir(config: ProjectConfig) -> str:
    raw_subdir = str(config.seeds.raw_subdir or "all")
    if raw_subdir not in RAW_SUBDIRS:
        raise ValueError(f"unsupported seeds.raw_subdir={raw_subdir}")
    return raw_subdir


def _iter_raw_seed_files(raw_dir: Path, raw_subdir: str) -> list[Path]:
    if raw_subdir == "all" or raw_dir.name in {"simple", "complex"}:
        return sorted(path for path in raw_dir.rglob("*") if path.is_file())
    scoped_root = raw_dir / raw_subdir
    if not scoped_root.exists():
        return []
    return sorted(path for path in scoped_root.rglob("*") if path.is_file())


def _assign_split(family: str, val_ratio: float, test_ratio: float) -> str:
    bucket = int(sha256_text(family)[:8], 16) % 10_000
    val_cutoff = int(val_ratio * 10_000)
    test_cutoff = int(test_ratio * 10_000)
    if bucket < test_cutoff:
        return "test"
    if bucket < test_cutoff + val_cutoff:
        return "val"
    return "train"


def _seed_from_payload(
    payload: dict[str, object],
    raw_path: Path,
    config: ProjectConfig,
    index: int = 0,
) -> SeedRecord:
    seed_code = str(payload.get("seed_code") or payload.get("code") or "").strip()
    if not seed_code:
        raise ValueError(f"missing seed_code in {raw_path}")
    sample_id = str(payload.get("sample_id") or f"{raw_path.stem}_{index}")
    family = str(payload.get("family") or sample_id)
    headers = list(payload.get("headers") or config.seeds.default_headers)
    record = SeedRecord(
        sample_id=sample_id,
        seed_code=seed_code,
        family=family,
        domain=str(payload.get("domain", "unknown")),
        source_origin=str(payload.get("source_origin", raw_path.name)),
        headers=headers,
        system=str(payload.get("system", "")),
        tags=list(payload.get("tags", [])),
        prompt_context=str(payload.get("prompt_context", "")),
        validation=dict(payload.get("validation", {})),
        raw_path=str(raw_path.relative_to(config.root_dir)),
    )
    record.text_hash = sha256_text(seed_code)
    record.normalized_hash = sha256_text(structural_fingerprint(seed_code))
    record.split = _assign_split(record.family, config.seeds.val_ratio, config.seeds.test_ratio)
    return record


def _seeds_from_c_file(raw_path: Path, config: ProjectConfig) -> list[SeedRecord]:
    seed_code = raw_path.read_text(encoding="utf-8")
    meta_path = raw_path.with_suffix(raw_path.suffix + ".meta.json")
    payload: dict[str, object] = {}
    if meta_path.exists():
        payload = read_json(meta_path)
    sample_id = str(payload.get("sample_id") or raw_path.stem)
    family = str(payload.get("family") or sample_id)
    headers = list(payload.get("headers") or config.seeds.default_headers)
    record = SeedRecord(
        sample_id=sample_id,
        seed_code=seed_code,
        family=family,
        domain=str(payload.get("domain", "unknown")),
        source_origin=str(payload.get("source_origin", raw_path.name)),
        headers=headers,
        system=str(payload.get("system", "")),
        tags=list(payload.get("tags", [])),
        prompt_context=str(payload.get("prompt_context", "")),
        validation=dict(payload.get("validation", {})),
        raw_path=str(raw_path.relative_to(config.root_dir)),
    )
    record.text_hash = sha256_text(seed_code)
    record.normalized_hash = sha256_text(structural_fingerprint(seed_code))
    record.split = _assign_split(record.family, config.seeds.val_ratio, config.seeds.test_ratio)
    return [record]


def load_raw_seeds(config: ProjectConfig) -> list[SeedRecord]:
    raw_dir = config.paths.raw_seed_dir
    files = _iter_raw_seed_files(raw_dir, _effective_raw_subdir(config))
    records: list[SeedRecord] = []
    for raw_path in files:
        if raw_path.name.endswith(".meta.json"):
            continue
        if raw_path.suffix == ".json":
            payload = read_json(raw_path)
            if isinstance(payload, list):
                for index, item in enumerate(payload):
                    records.append(_seed_from_payload(item, raw_path, config, index))
            else:
                records.append(_seed_from_payload(payload, raw_path, config))
        elif raw_path.suffix == ".jsonl":
            for index, item in enumerate(read_jsonl(raw_path)):
                records.append(_seed_from_payload(item, raw_path, config, index))
        elif raw_path.suffix == ".c":
            records.extend(_seeds_from_c_file(raw_path, config))
    return records


def prepare_seeds(config: ProjectConfig) -> dict[str, int]:
    raw_records = load_raw_seeds(config)
    curated: list[SeedRecord] = []
    duplicates: list[dict[str, str]] = []
    seen_sample_ids: set[str] = set()
    seen_fingerprints: dict[str, str] = {}

    for record in raw_records:
        if record.sample_id in config.seeds.blacklist_sample_ids:
            duplicates.append(
                {
                    "sample_id": record.sample_id,
                    "duplicate_of": "blacklisted_sample_id",
                    "reason": "blacklisted_sample_id",
                }
            )
            continue
        if record.family in config.seeds.blacklist_families:
            duplicates.append(
                {
                    "sample_id": record.sample_id,
                    "duplicate_of": "blacklisted_family",
                    "reason": "blacklisted_family",
                }
            )
            continue
        if record.sample_id in seen_sample_ids:
            duplicates.append(
                {
                    "sample_id": record.sample_id,
                    "duplicate_of": record.sample_id,
                    "reason": "duplicate_sample_id",
                }
            )
            continue
        duplicate_of = seen_fingerprints.get(record.normalized_hash)
        if duplicate_of:
            duplicates.append(
                {
                    "sample_id": record.sample_id,
                    "duplicate_of": duplicate_of,
                    "reason": "duplicate_normalized_hash",
                }
            )
            continue
        seen_sample_ids.add(record.sample_id)
        seen_fingerprints[record.normalized_hash] = record.sample_id
        curated.append(record)

    write_jsonl_atomic(config.paths.curated_seed_manifest, [item.to_dict() for item in curated])
    write_jsonl_atomic(config.paths.duplicate_seed_manifest, duplicates)

    split_counts = defaultdict(int)
    for record in curated:
        split_counts[record.split] += 1
    return {
        "raw_seed_count": len(raw_records),
        "curated_seed_count": len(curated),
        "duplicate_count": len(duplicates),
        "train_count": split_counts["train"],
        "val_count": split_counts["val"],
        "test_count": split_counts["test"],
    }


def load_curated_seeds(config: ProjectConfig) -> list[SeedRecord]:
    return [SeedRecord.from_dict(item) for item in read_jsonl(config.paths.curated_seed_manifest)]
