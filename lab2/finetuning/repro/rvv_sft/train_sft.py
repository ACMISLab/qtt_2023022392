from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from rvv_sft.io_utils import ensure_parent, read_json, read_jsonl, resolve_workspace_path, write_json_atomic
from rvv_sft.sft_source_filter import filter_records_by_source, resolve_excluded_sources


DEFAULT_CONFIG_PATH = Path("configs/train_repro.json")


@dataclass
class LoraTrainingConfig:
    target_modules: list[str]
    r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    bias: str = "none"


@dataclass
class TrainerRuntimeConfig:
    max_seq_length: int = 6144
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_train_epochs: float = 4.0
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 3
    seed: int = 42
    dataloader_num_workers: int = 4
    ddp_find_unused_parameters: bool = False
    optim: str = "adamw_torch_fused"
    bf16: bool = True
    tf32: bool = True
    gradient_checkpointing: bool = True
    use_cache: bool = False
    attn_implementation: str = "sdpa"
    save_safetensors: bool = True
    early_stopping_patience: int = 3


@dataclass
class SFTTrainingConfig:
    run_id: str
    base_model_name: str
    model_path: str
    dataset_dir: Path
    exclude_sources: list[str]
    output_root: Path
    do_merge: bool
    resume_from_checkpoint: str | None
    lora: LoraTrainingConfig
    trainer: TrainerRuntimeConfig


@dataclass
class RunPaths:
    run_dir: Path
    checkpoints_dir: Path
    adapter_dir: Path
    merged_dir: Path
    logs_dir: Path
    metrics_dir: Path
    train_config_path: Path
    token_stats_path: Path
    eval_test_path: Path
    run_summary_path: Path
    train_metrics_path: Path
    log_history_path: Path


class RightPadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_length = max(len(feature["input_ids"]) for feature in features)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for feature in features:
            pad_count = max_length - len(feature["input_ids"])
            input_ids.append(list(feature["input_ids"]) + [self.pad_token_id] * pad_count)
            attention_mask.append([1] * len(feature["input_ids"]) + [0] * pad_count)
            labels.append(list(feature["labels"]) + [-100] * pad_count)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class PreTokenizedDataset:
    def __init__(self, examples: list[dict[str, Any]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rvv-sft-train")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--model-path", default=os.environ.get("QWEN_MODEL_PATH", ""))
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--exclude-source", action="append", default=None)
    parser.add_argument("--include-all-sources", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--do-merge", dest="do_merge", action="store_true", default=True)
    parser.add_argument("--no-merge", dest="do_merge", action="store_false")
    parser.add_argument("--local-rank", type=int, default=None)
    parser.add_argument("--local_rank", type=int, default=None)
    return parser


def default_run_id(prefix: str = "rvv_sft_stage1") -> str:
    return datetime.now(timezone.utc).strftime(f"{prefix}_%Y%m%dT%H%M%SZ")


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def load_training_config(
    config_path: str | Path,
    *,
    model_path: str | None = None,
    dataset_dir: str | Path | None = None,
    exclude_sources: Sequence[str] | None = None,
    include_all_sources: bool = False,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    resume_from_checkpoint: str | None = None,
    do_merge: bool = True,
    cwd: Path | None = None,
) -> SFTTrainingConfig:
    workspace_root = (cwd or Path.cwd()).resolve()
    payload = read_json(Path(config_path))

    resolved_dataset_dir = resolve_workspace_path(
        workspace_root,
        dataset_dir or payload.get("dataset_dir", "data/rvv_sft"),
    )
    resolved_output_root = resolve_workspace_path(
        workspace_root,
        output_dir or payload.get("output_dir", "data/rvv_sft_training"),
    )
    effective_model_path = model_path or str(payload.get("model_path", "")).strip()
    if not effective_model_path:
        raise ValueError("model path is required via --model-path or QWEN_MODEL_PATH")
    resolved_excluded_sources = resolve_excluded_sources(
        config_value=payload.get("exclude_sources"),
        config_has_value="exclude_sources" in payload,
        cli_values=exclude_sources,
        include_all_sources=include_all_sources,
    )

    lora_payload = payload.get("lora", {})
    trainer_payload = payload.get("trainer", {})
    return SFTTrainingConfig(
        run_id=run_id or str(payload.get("run_id", "")).strip() or default_run_id(),
        base_model_name=str(payload.get("base_model_name", "Qwen2.5-Coder-7B-Instruct")),
        model_path=effective_model_path,
        dataset_dir=resolved_dataset_dir,
        exclude_sources=resolved_excluded_sources,
        output_root=resolved_output_root,
        do_merge=do_merge,
        resume_from_checkpoint=resume_from_checkpoint,
        lora=LoraTrainingConfig(
            target_modules=list(
                lora_payload.get(
                    "target_modules",
                    [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                )
            ),
            r=int(lora_payload.get("r", 64)),
            lora_alpha=int(lora_payload.get("lora_alpha", 128)),
            lora_dropout=float(lora_payload.get("lora_dropout", 0.05)),
            bias=str(lora_payload.get("bias", "none")),
        ),
        trainer=TrainerRuntimeConfig(
            max_seq_length=int(trainer_payload.get("max_seq_length", 6144)),
            per_device_train_batch_size=int(
                trainer_payload.get("per_device_train_batch_size", 2)
            ),
            per_device_eval_batch_size=int(
                trainer_payload.get("per_device_eval_batch_size", 1)
            ),
            gradient_accumulation_steps=int(
                trainer_payload.get("gradient_accumulation_steps", 8)
            ),
            num_train_epochs=float(trainer_payload.get("num_train_epochs", 4)),
            learning_rate=float(trainer_payload.get("learning_rate", 1e-4)),
            weight_decay=float(trainer_payload.get("weight_decay", 0.01)),
            warmup_ratio=float(trainer_payload.get("warmup_ratio", 0.03)),
            lr_scheduler_type=str(trainer_payload.get("lr_scheduler_type", "cosine")),
            max_grad_norm=float(trainer_payload.get("max_grad_norm", 1.0)),
            logging_steps=int(trainer_payload.get("logging_steps", 10)),
            eval_steps=int(trainer_payload.get("eval_steps", 50)),
            save_steps=int(trainer_payload.get("save_steps", 50)),
            save_total_limit=int(trainer_payload.get("save_total_limit", 3)),
            seed=int(trainer_payload.get("seed", 42)),
            dataloader_num_workers=int(trainer_payload.get("dataloader_num_workers", 4)),
            ddp_find_unused_parameters=bool(
                trainer_payload.get("ddp_find_unused_parameters", False)
            ),
            optim=str(trainer_payload.get("optim", "adamw_torch_fused")),
            bf16=bool(trainer_payload.get("bf16", True)),
            tf32=bool(trainer_payload.get("tf32", True)),
            gradient_checkpointing=bool(
                trainer_payload.get("gradient_checkpointing", True)
            ),
            use_cache=bool(trainer_payload.get("use_cache", False)),
            attn_implementation=str(
                trainer_payload.get("attn_implementation", "sdpa")
            ),
            save_safetensors=bool(trainer_payload.get("save_safetensors", True)),
            early_stopping_patience=int(
                trainer_payload.get("early_stopping_patience", 3)
            ),
        ),
    )


def build_run_paths(config: SFTTrainingConfig) -> RunPaths:
    run_dir = config.output_root / config.run_id
    return RunPaths(
        run_dir=run_dir,
        checkpoints_dir=run_dir / "checkpoints",
        adapter_dir=run_dir / "adapter",
        merged_dir=run_dir / "merged",
        logs_dir=run_dir / "logs",
        metrics_dir=run_dir / "metrics",
        train_config_path=run_dir / "train_config.json",
        token_stats_path=run_dir / "token_stats.json",
        eval_test_path=run_dir / "eval_test.json",
        run_summary_path=run_dir / "metrics" / "run_summary.json",
        train_metrics_path=run_dir / "metrics" / "train_metrics.json",
        log_history_path=run_dir / "metrics" / "log_history.json",
    )


def load_split_records(dataset_dir: Path, split_name: str) -> list[dict[str, Any]]:
    split_path = dataset_dir / f"dataset.{split_name}.jsonl"
    if not split_path.exists():
        raise FileNotFoundError(f"missing dataset split: {split_path}")
    return read_jsonl(split_path)


def filter_split_records(
    records: list[dict[str, Any]],
    *,
    split_name: str,
    excluded_sources: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    filtered_records, summary = filter_records_by_source(
        records,
        excluded_sources=excluded_sources,
    )
    return filtered_records, {"split": split_name, **summary}


def normalize_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    raw_messages = record.get("messages")
    if not raw_messages:
        prompt = str(record.get("prompt", "")).strip()
        response = str(record.get("response", "")).strip()
        if not prompt or not response:
            raise ValueError(f"record is missing messages/prompt/response: {record.get('id', '')}")
        raw_messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    messages: list[dict[str, str]] = []
    for item in raw_messages:
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", ""))
        if not role:
            raise ValueError(f"message is missing role: {record.get('id', '')}")
        messages.append({"role": role, "content": content})
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError(f"last message must be assistant: {record.get('id', '')}")
    return messages


def build_supervised_example(
    record: dict[str, Any],
    tokenizer: Any,
    *,
    max_seq_length: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    messages = normalize_messages(record)
    prompt_messages = messages[:-1]
    full_text = str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    )
    prompt_text = str(
        tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    )
    if not full_text.startswith(prompt_text):
        raise ValueError(f"chat template string prefix mismatch for {record.get('id', '')}")

    full_ids: list[int]
    assistant_ids: list[int]
    first_supervised_index: int
    encoded: Any | None = None
    try:
        encoded = tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
    except (NotImplementedError, TypeError, ValueError):
        encoded = None

    if encoded is not None and "offset_mapping" in encoded:
        full_ids = list(encoded["input_ids"])
        offsets = list(encoded["offset_mapping"])
        boundary = len(prompt_text)
        labels = []
        for token_id, (start, end) in zip(full_ids, offsets):
            start = int(start)
            end = int(end)
            if end <= boundary:
                labels.append(-100)
            elif start >= boundary:
                labels.append(int(token_id))
            else:
                # Boundary-spanning tokens cannot be partially supervised safely.
                labels.append(-100)
        first_supervised_index = next(
            (index for index, label in enumerate(labels) if label != -100),
            len(labels),
        )
        if any(label == -100 for label in labels[first_supervised_index:]):
            raise ValueError(f"non-prefix label mask for {record.get('id', '')}")
        assistant_ids = full_ids[first_supervised_index:]
    else:
        full_ids = list(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        prompt_ids = list(
            tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(f"chat template prefix mismatch for {record.get('id', '')}")
        first_supervised_index = len(prompt_ids)
        assistant_ids = full_ids[first_supervised_index:]
        labels = [-100] * first_supervised_index + list(assistant_ids)

    if not assistant_ids:
        raise ValueError(f"assistant content produced no supervised tokens for {record.get('id', '')}")

    input_ids = list(full_ids)
    truncation_strategy = "none"
    if len(input_ids) > max_seq_length:
        if len(assistant_ids) >= max_seq_length:
            input_ids = list(assistant_ids[:max_seq_length])
            labels = list(assistant_ids[:max_seq_length])
            truncation_strategy = "assistant_only_head"
        else:
            prompt_keep = max_seq_length - len(assistant_ids)
            input_ids = list(full_ids[first_supervised_index - prompt_keep :])
            labels = [-100] * prompt_keep + list(assistant_ids)
            truncation_strategy = "trim_prompt_left"

    metadata = {
        "id": record.get("id", ""),
        "source": record.get("source", ""),
        "split": record.get("split", ""),
        "prompt_chars": len(str(record.get("prompt", ""))),
        "response_chars": len(str(record.get("response", ""))),
        "prompt_tokens": first_supervised_index,
        "assistant_tokens": len(assistant_ids),
        "total_tokens": len(full_ids),
        "kept_tokens": len(input_ids),
        "truncated": truncation_strategy != "none",
        "truncation_strategy": truncation_strategy,
        "supervised_tokens_after_truncation": sum(1 for label in labels if label != -100),
    }
    return {
        "input_ids": input_ids,
        "labels": labels,
    }, metadata


def summarize_lengths(values: Sequence[int]) -> dict[str, int]:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}

    def percentile(percent: float) -> int:
        index = int((len(ordered) - 1) * percent)
        return ordered[index]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": ordered[-1],
    }


def build_tokenized_split(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_seq_length: int,
) -> tuple[PreTokenizedDataset, dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []
    truncated_ids: list[str] = []
    for record in records:
        example, row = build_supervised_example(
            record,
            tokenizer,
            max_seq_length=max_seq_length,
        )
        examples.append(example)
        stats_rows.append(row)
        if row["truncated"]:
            truncated_ids.append(str(row["id"]))
    summary = {
        "record_count": len(records),
        "truncated_count": len(truncated_ids),
        "truncated_ids": truncated_ids[:50],
        "prompt_chars": summarize_lengths([int(item["prompt_chars"]) for item in stats_rows]),
        "response_chars": summarize_lengths([int(item["response_chars"]) for item in stats_rows]),
        "prompt_tokens": summarize_lengths([int(item["prompt_tokens"]) for item in stats_rows]),
        "assistant_tokens": summarize_lengths(
            [int(item["assistant_tokens"]) for item in stats_rows]
        ),
        "total_tokens": summarize_lengths([int(item["total_tokens"]) for item in stats_rows]),
        "kept_tokens": summarize_lengths([int(item["kept_tokens"]) for item in stats_rows]),
        "supervised_tokens_after_truncation": summarize_lengths(
            [int(item["supervised_tokens_after_truncation"]) for item in stats_rows]
        ),
        "truncation_strategy_counts": count_values(
            [str(item["truncation_strategy"]) for item in stats_rows]
        ),
    }
    return PreTokenizedDataset(examples), summary


def count_values(values: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def collect_environment_summary() -> dict[str, Any]:
    import torch
    import transformers

    summary: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
    }
    try:
        import datasets

        summary["datasets_version"] = datasets.__version__
    except Exception:
        summary["datasets_version"] = ""
    try:
        import peft

        summary["peft_version"] = peft.__version__
    except Exception:
        summary["peft_version"] = ""

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path.cwd(),
            text=True,
        ).strip()
        summary["git_commit"] = commit
    except Exception:
        summary["git_commit"] = ""

    try:
        changed = subprocess.check_output(
            ["git", "status", "--short"],
            cwd=Path.cwd(),
            text=True,
        ).splitlines()
        summary["git_changed_paths"] = changed[:50]
        summary["git_changed_count"] = len(changed)
    except Exception:
        summary["git_changed_paths"] = []
        summary["git_changed_count"] = 0
    return summary


def ensure_runtime_dirs(paths: RunPaths) -> None:
    for directory in (
        paths.run_dir,
        paths.checkpoints_dir,
        paths.logs_dir,
        paths.metrics_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def save_effective_config(config: SFTTrainingConfig, paths: RunPaths) -> None:
    payload = asdict(config)
    payload["dataset_dir"] = str(config.dataset_dir)
    payload["output_root"] = str(config.output_root)
    payload["model_path"] = "<provided-at-runtime>"
    write_json_atomic(paths.train_config_path, payload)


def merge_adapter(
    *,
    model_path: str,
    adapter_dir: Path,
    merged_dir: Path,
    tokenizer: Any,
    attn_implementation: str,
) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        attn_implementation=attn_implementation,
    )
    merged_model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged_model = merged_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)


def train_sft(config: SFTTrainingConfig) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if config.trainer.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    paths = build_run_paths(config)
    if is_main_process():
        ensure_runtime_dirs(paths)
        save_effective_config(config, paths)

    set_seed(config.trainer.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"

    split_records = {
        "train": load_split_records(config.dataset_dir, "train"),
        "val": load_split_records(config.dataset_dir, "val"),
        "test": load_split_records(config.dataset_dir, "test"),
    }
    split_filter_summary: dict[str, Any] = {}
    for split_name, records in list(split_records.items()):
        filtered_records, filter_summary = filter_split_records(
            records,
            split_name=split_name,
            excluded_sources=config.exclude_sources,
        )
        split_records[split_name] = filtered_records
        split_filter_summary[split_name] = filter_summary

    if not split_records["train"]:
        raise ValueError(
            f"train split is empty after source filtering; excluded_sources={config.exclude_sources}"
        )

    datasets_by_split: dict[str, PreTokenizedDataset] = {}
    token_stats: dict[str, Any] = {}
    for split_name, records in split_records.items():
        dataset, stats = build_tokenized_split(
            records,
            tokenizer,
            max_seq_length=config.trainer.max_seq_length,
        )
        datasets_by_split[split_name] = dataset
        token_stats[split_name] = stats
    token_stats["dataset_filter"] = {
        "excluded_sources": list(config.exclude_sources),
        "splits": split_filter_summary,
    }

    if is_main_process():
        write_json_atomic(paths.token_stats_path, token_stats)

    model = AutoModelForCausalLM.from_pretrained(
        config.model_path,
        torch_dtype=torch.bfloat16 if config.trainer.bf16 else None,
        attn_implementation=config.trainer.attn_implementation,
    )
    model.config.use_cache = config.trainer.use_cache
    if config.trainer.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        bias=config.lora.bias,
        task_type="CAUSAL_LM",
        target_modules=config.lora.target_modules,
    )
    model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir=str(paths.checkpoints_dir),
        logging_dir=str(paths.logs_dir),
        eval_strategy="steps",
        save_strategy="steps",
        logging_strategy="steps",
        logging_steps=config.trainer.logging_steps,
        eval_steps=config.trainer.eval_steps,
        save_steps=config.trainer.save_steps,
        save_total_limit=config.trainer.save_total_limit,
        per_device_train_batch_size=config.trainer.per_device_train_batch_size,
        per_device_eval_batch_size=config.trainer.per_device_eval_batch_size,
        gradient_accumulation_steps=config.trainer.gradient_accumulation_steps,
        num_train_epochs=config.trainer.num_train_epochs,
        learning_rate=config.trainer.learning_rate,
        weight_decay=config.trainer.weight_decay,
        warmup_ratio=config.trainer.warmup_ratio,
        lr_scheduler_type=config.trainer.lr_scheduler_type,
        max_grad_norm=config.trainer.max_grad_norm,
        dataloader_num_workers=config.trainer.dataloader_num_workers,
        ddp_find_unused_parameters=config.trainer.ddp_find_unused_parameters,
        bf16=config.trainer.bf16,
        tf32=config.trainer.tf32,
        gradient_checkpointing=config.trainer.gradient_checkpointing,
        save_safetensors=config.trainer.save_safetensors,
        optim=config.trainer.optim,
        seed=config.trainer.seed,
        report_to=[],
        remove_unused_columns=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        label_names=["labels"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets_by_split["train"],
        eval_dataset=datasets_by_split["val"],
        data_collator=RightPadCollator(tokenizer.pad_token_id),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=config.trainer.early_stopping_patience
            )
        ],
    )

    train_output = trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
    trainer.save_state()
    trainer.log_metrics("train", train_output.metrics)
    trainer.save_metrics("train", train_output.metrics)

    eval_test_metrics = trainer.evaluate(
        eval_dataset=datasets_by_split["test"],
        metric_key_prefix="test",
    )

    if trainer.is_world_process_zero():
        ensure_parent(paths.train_metrics_path)
        trainer.save_model(paths.adapter_dir)
        tokenizer.save_pretrained(paths.adapter_dir)
        write_json_atomic(paths.train_metrics_path, train_output.metrics)
        write_json_atomic(paths.eval_test_path, eval_test_metrics)
        write_json_atomic(paths.log_history_path, trainer.state.log_history)
        if config.do_merge:
            merge_adapter(
                model_path=config.model_path,
                adapter_dir=paths.adapter_dir,
                merged_dir=paths.merged_dir,
                tokenizer=tokenizer,
                attn_implementation=config.trainer.attn_implementation,
            )
        run_summary = {
            "run_id": config.run_id,
            "base_model_name": config.base_model_name,
            "model_path": "<provided-at-runtime>",
            "dataset_dir": str(config.dataset_dir),
            "exclude_sources": list(config.exclude_sources),
            "dataset_filter": {
                "excluded_sources": list(config.exclude_sources),
                "splits": split_filter_summary,
            },
            "output_root": str(config.output_root),
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "global_batch_size": (
                config.trainer.per_device_train_batch_size
                * config.trainer.gradient_accumulation_steps
                * max(1, int(os.environ.get("WORLD_SIZE", "1")))
            ),
            "environment": collect_environment_summary(),
        }
        write_json_atomic(paths.run_summary_path, run_summary)

    return {
        "run_id": config.run_id,
        "run_dir": str(paths.run_dir),
        "adapter_dir": str(paths.adapter_dir),
        "merged_dir": str(paths.merged_dir) if config.do_merge else "",
        "token_stats_path": str(paths.token_stats_path),
        "eval_test_path": str(paths.eval_test_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_training_config(
        args.config,
        model_path=args.model_path,
        dataset_dir=args.dataset_dir,
        exclude_sources=args.exclude_source,
        include_all_sources=args.include_all_sources,
        output_dir=args.output_dir,
        run_id=args.run_id,
        resume_from_checkpoint=args.resume_from_checkpoint,
        do_merge=args.do_merge,
    )
    result = train_sft(config)
    if is_main_process():
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
