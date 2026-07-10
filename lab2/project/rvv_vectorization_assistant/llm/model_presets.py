"""
Model presets for selecting a provider configuration by a single name.

These presets are derived from docs/model_configs.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ModelPreset:
    id: str
    model: str
    base_url: str
    api_key_env: str
    api_format: str = "chat_completions"  # chat_completions | responses
    default_params: Optional[Dict[str, Any]] = None


def get_model_presets() -> Dict[str, ModelPreset]:
    presets = [
        # Open-source (Alibaba Cloud DashScope compatible-mode, chat_completions)
        ModelPreset(
            id="qwen_qwen2.5-coder-7b-instruct",
            model="qwen2.5-coder-7b-instruct",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key_env="DASHSCOPE_API_KEY",
            api_format="chat_completions",
        ),
        ModelPreset(
            id="qwen_qwen2.5-coder-32b-instruct",
            model="Qwen/Qwen2.5-Coder-32B-Instruct",
            base_url="https://api.siliconflow.cn/v1",
            api_key_env="SILICONFLOW_API_KEY",
            api_format="chat_completions",
        ),
        ModelPreset(
            id="deepseek-ai_deepseek-r1-distill-qwen-14b",
            model="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            base_url="https://api.siliconflow.cn/v1",
            api_key_env="SILICONFLOW_API_KEY",
            api_format="chat_completions",
        ),
        ModelPreset(
            id="deepseek-v3.2",
            model="deepseek-ai/DeepSeek-V3.2",
            base_url="https://api.siliconflow.cn/v1",
            api_key_env="SILICONFLOW_API_KEY",
            api_format="chat_completions",
        ),
        # Closed-source (Tabcode Claude gateway, chat_completions)
        ModelPreset(
            id="claude-haiku-4-5",
            model="claude-haiku-4-5-20251001",
            base_url="https://api.tabcode.cc/claude",
            api_key_env="PACKY_API_KEY",
            api_format="chat_completions",
        ),
        # Alias mentioned in docs/model_configs.md (closed-source multi-model script)
        ModelPreset(
            id="claude-haiku-4-5-20251001",
            model="claude-haiku-4-5-20251001",
            base_url="https://api.tabcode.cc/claude",
            api_key_env="PACKY_API_KEY",
            api_format="chat_completions",
        ),
        # Closed-source (Tabcode OpenAI gateway, Responses API)
        ModelPreset(
            id="gpt-5",
            model="gpt-5",
            base_url="https://api.tabcode.cc/openai",
            api_key_env="PACKY_API_KEY",
            api_format="responses",
            default_params={
                "temperature": 0.1,
                "max_tokens": 8000,
                "timeout": 3600,
                "reasoning_effort": "high",
            },
        ),
        ModelPreset(
            id="gpt-5.2-codex",
            model="gpt-5.2-codex",
            base_url="https://api.tabcode.cc/openai",
            api_key_env="PACKY_API_KEY",
            api_format="responses",
            default_params={
                "temperature": 0.1,
                "max_tokens": 8000,
                "timeout": 3600,
                "reasoning_effort": "high",
            },
        ),
        # Mentioned without explicit full override in docs; provide a best-effort preset.
        ModelPreset(
            id="gemini-3-flash-preview",
            model="gemini-3-flash-preview",
            base_url="https://api-slb.packyapi.com/v1",
            api_key_env="PACKY_API_KEY",
            api_format="chat_completions",
        ),
    ]

    return {p.id: p for p in presets}


def resolve_model_preset(name: str) -> ModelPreset:
    key = (name or "").strip()
    presets = get_model_presets()
    if key in presets:
        return presets[key]
    raise KeyError(f"unknown model preset: {name}")
