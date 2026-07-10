from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from rvv_sft.config import ProjectConfig
from rvv_sft.io_utils import ensure_within_root, read_jsonl, write_json_atomic, write_jsonl_atomic


DEFAULT_EXCLUDED_SFT_SOURCES = ("cpp_kernel_pair",)
SFT_FILTER_ROOT_DIR = Path("data/rvv_sft")


def _default_run_id(prefix: str) -> str:
    return datetime.now(timezone.utc).strftime(f"{prefix}_%Y%m%dT%H%M%SZ")


def _relative_to_root(config: ProjectConfig, path: Path) -> str:
    try:
        return str(path.relative_to(config.root_dir))
    except ValueError:
        return str(path)


def _default_output_paths(
    config: ProjectConfig,
    *,
    run_id: str,
) -> tuple[Path, Path]:
    output_dir = config.root_dir / SFT_FILTER_ROOT_DIR / run_id
    return output_dir / "dataset.jsonl", output_dir / "summary.json"


def _split_output_path(dataset_path: Path, split_name: str) -> Path:
    return dataset_path.parent / f"{dataset_path.stem}.{split_name}{dataset_path.suffix}"


def _normalize_source_names(values: Sequence[str] | str | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        raw_values: Iterable[str] = [values]
    else:
        raw_values = values

    normalized: list[str] = []
    seen: set[str] = set()
    for value in raw_values:
        name = str(value).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        normalized.append(name)
    return normalized


def resolve_excluded_sources(
    *,
    config_value: Sequence[str] | str | None,
    config_has_value: bool,
    cli_values: Sequence[str] | None,
    include_all_sources: bool,
    default_sources: Sequence[str] = DEFAULT_EXCLUDED_SFT_SOURCES,
) -> list[str]:
    if include_all_sources:
        return []
    if cli_values is not None:
        return _normalize_source_names(cli_values)
    if config_has_value:
        return _normalize_source_names(config_value)
    return _normalize_source_names(default_sources)


def filter_records_by_source(
    records: Sequence[dict[str, Any]],
    *,
    excluded_sources: Sequence[str] | str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    active_excluded_sources = _normalize_source_names(excluded_sources)
    blocked = set(active_excluded_sources)
    input_source_counts: Counter[str] = Counter()
    kept_source_counts: Counter[str] = Counter()
    filtered_source_counts: Counter[str] = Counter()
    kept_records: list[dict[str, Any]] = []

    for record in records:
        source = str(record.get("source", "")).strip()
        input_source_counts[source] += 1
        if source in blocked:
            filtered_source_counts[source] += 1
            continue
        kept_records.append(dict(record))
        kept_source_counts[source] += 1

    summary = {
        "excluded_sources": active_excluded_sources,
        "input_count": len(records),
        "kept_count": len(kept_records),
        "filtered_count": len(records) - len(kept_records),
        "input_source_counts": dict(input_source_counts),
        "kept_source_counts": dict(kept_source_counts),
        "filtered_source_counts": dict(filtered_source_counts),
    }
    return kept_records, summary


def _load_dataset_split(dataset_dir: Path, split_name: str) -> list[dict[str, Any]]:
    split_path = dataset_dir / f"dataset.{split_name}.jsonl"
    if not split_path.exists():
        raise FileNotFoundError(f"missing dataset split: {split_path}")
    return read_jsonl(split_path)


def _write_dataset_with_splits(
    dataset_path: Path,
    split_records: dict[str, Sequence[dict[str, Any]]],
) -> Counter[str]:
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    all_records = [
        dict(record)
        for split_name in ("train", "val", "test")
        for record in split_records.get(split_name, [])
    ]
    write_jsonl_atomic(dataset_path, all_records)
    split_counts: Counter[str] = Counter()
    for split_name in ("train", "val", "test"):
        payload = [dict(record) for record in split_records.get(split_name, [])]
        split_counts[split_name] = len(payload)
        write_jsonl_atomic(_split_output_path(dataset_path, split_name), payload)
    return split_counts


def filter_sft_dataset_sources(
    config: ProjectConfig,
    *,
    dataset_dir: Path,
    exclude_sources: Sequence[str] | None = None,
    include_all_sources: bool = False,
    run_id: str | None = None,
    output_path: Path | None = None,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    active_dataset_dir = ensure_within_root(config.root_dir, dataset_dir)
    active_excluded_sources = resolve_excluded_sources(
        config_value=None,
        config_has_value=False,
        cli_values=exclude_sources,
        include_all_sources=include_all_sources,
    )
    active_run_id = run_id or _default_run_id("rvv_sft_filtered")

    dataset_path, default_summary_path = _default_output_paths(config, run_id=active_run_id)
    if output_path is not None:
        dataset_path = ensure_within_root(config.root_dir, output_path)
    active_summary_path = ensure_within_root(config.root_dir, summary_path or default_summary_path)

    split_records: dict[str, list[dict[str, Any]]] = {}
    split_summaries: dict[str, dict[str, Any]] = {}
    input_source_counts: Counter[str] = Counter()
    output_source_counts: Counter[str] = Counter()
    filtered_source_counts: Counter[str] = Counter()
    for split_name in ("train", "val", "test"):
        raw_records = _load_dataset_split(active_dataset_dir, split_name)
        filtered_records, filter_summary = filter_records_by_source(
            raw_records,
            excluded_sources=active_excluded_sources,
        )
        split_records[split_name] = filtered_records
        split_summaries[split_name] = filter_summary
        input_source_counts.update(filter_summary["input_source_counts"])
        output_source_counts.update(filter_summary["kept_source_counts"])
        filtered_source_counts.update(filter_summary["filtered_source_counts"])

    split_counts = _write_dataset_with_splits(dataset_path, split_records)
    record_count = sum(split_counts.values())
    summary = {
        "run_id": active_run_id,
        "source_dataset_dir": _relative_to_root(config, active_dataset_dir),
        "output_path": _relative_to_root(config, dataset_path),
        "summary_path": _relative_to_root(config, active_summary_path),
        "excluded_sources": active_excluded_sources,
        "record_count": record_count,
        "split_counts": dict(split_counts),
        "input_source_counts": dict(input_source_counts),
        "source_counts": dict(output_source_counts),
        "filtered_source_counts": dict(filtered_source_counts),
        "split_filter_summary": split_summaries,
    }
    write_json_atomic(active_summary_path, summary)
    return summary
