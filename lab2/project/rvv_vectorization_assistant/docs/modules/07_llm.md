# 模块设计文档 - llm（LLM客户端）

## 0. 目录
- [1. 模块概述](#1-模块概述)
- [2. 数据模型](#2-数据模型)
- [3. 接口设计](#3-接口设计)
- [4. 配置格式](#4-配置格式)
- [5. 重试策略](#5-重试策略)
- [6. 使用示例](#6-使用示例)
- [7. 异常处理](#7-异常处理)
- [8. 从原项目复用](#8-从原项目复用)
- [9. 文件结构](#9-文件结构)

## 1. 模块概述

### 1.1 职责
- 封装 LLM API 调用（OpenAI 兼容接口）
- 处理请求重试和错误恢复
- 管理 API 密钥和配置
- 提供响应缓存机制
- 提供统一的调用接口

### 1.2 依赖
- config: 获取 LLM 配置（api_key, base_url, model 等）
- 标准库: `json`, `time`, `hashlib`, `asyncio`
- 外部库: `openai`（OpenAI 兼容客户端）

### 1.3 核心设计理念
- **异步优先**: 使用 async/await 支持高并发请求
- **缓存机制**: LRU 缓存 + TTL 过期策略，减少重复请求
- **统一接口**: 基于 OpenAI 兼容协议，支持多种 LLM 提供商
- **配置驱动**: 所有参数从配置文件读取，支持运行时刷新

## 2. 数据模型

> 参考实现（以代码为准）：`rvv_intrinsics_optimizer/llm/models.py`

### 2.1 LLMRequest（请求）
| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| prompt | str | - | 提示词 |
| model | str | `""` | 模型名称（可通过 `kwargs["model"]` 覆盖） |
| max_tokens | Optional[int] | `None` | 最大生成 token |
| temperature | Optional[float] | `None` | 温度 |
| top_p | Optional[float] | `None` | top_p |
| stop | Optional[List[str]] | `None` | 停止序列（OpenAI 兼容字段 `stop`） |
| request_id | str | 自动生成 | 请求 ID（默认 `req_YYYYMMDD_HHMMSS_xxx`） |
| metadata | Dict[str, Any] | `{}` | 元数据（可携带业务侧信息） |
| timestamp | datetime | `now()` | 请求创建时间 |
| source_module | str | `""` | 调用来源模块 |
| request_type | str | `""` | 请求类型 |
| context | Dict[str, Any] | `{}` | 上下文信息 |
| parameters | Dict[str, Any] | `{}` | 模型参数（业务侧扩展） |

主要方法：`to_dict()`（用于 Provider 请求载荷构建）。

### 2.2 LLMResponse（响应）
| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| content | str | - | 响应文本（失败时可能为空字符串） |
| model | str | `""` | 响应使用的模型 |
| finish_reason | str | `""` | 完成原因 |
| request_id | str | `""` | 请求 ID |
| response_time | float | `0.0` | 响应耗时（秒） |
| token_usage | Dict[str, int] | `{}` | token 使用（如 `total_tokens`） |
| raw_response | Dict[str, Any] | `{}` | 原始响应内容 |
| error | Optional[str] | `None` | 错误信息 |
| success | bool | `True` | 是否成功 |
| timestamp | datetime | `now()` | 响应时间戳 |
| usage | Dict[str, int] | `{}` | 兼容旧字段名 |

主要方法：
- `get_code()`：提取 C/C++ 代码块（```` ```c ... ``` ````）或内联代码
- `get_explanation()`：提取解释文本（去除代码块）
- `is_valid_code()`：对提取代码做基础有效性校验
- `to_dict()`：序列化（包含 `extracted_code` / `explanation` / `is_valid_code`）

### 2.3 ModelInfo（模型信息）
| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| name | str | - | 模型名 |
| provider | str | - | 提供商名（如 OpenAI / DeepSeek 等） |
| max_tokens | int | `4096` | 单次最大生成 token |
| context_window | int | `4096` | 上下文窗口 |
| supports_streaming | bool | `False` | 是否支持流式 |
| pricing | Dict[str, float] | `{}` | 定价（可选） |
| capabilities | List[str] | `[]` | 能力标签（如 `code_generation`） |

### 2.4 ProviderConfig（提供商配置）
| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| base_url | str | - | API 基础 URL（通常以 `/v1` 结尾） |
| api_key | str | - | API Key |
| model | str | - | 默认模型 |
| timeout | int | `300` | HTTP 超时（秒） |
| max_retries | int | `3` | 最大重试次数 |
| retry_delay | int | `2` | 重试基准延迟（用于指数退避） |
| headers | Dict[str, str] | `{}` | 额外请求头 |
| generation_params | Dict[str, Any] | `{}` | 生成参数默认值（来自 `llm.generation`） |

主要方法：
- `validate()`：对必填项与数值范围做校验
- `to_dict()`：用于状态展示（会隐藏 `api_key`）

### 2.5 RequestStats（统计）
| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| total_requests | int | `0` | 总请求数 |
| successful_requests | int | `0` | 成功数 |
| failed_requests | int | `0` | 失败数 |
| total_tokens | int | `0` | 总 token 数（按 `token_usage["total_tokens"]` 聚合） |
| total_response_time | float | `0.0` | 总耗时 |
| error_types | Dict[str, int] | `{}` | 错误类型统计 |

主要方法：`add_request()` / `reset()` / `to_dict()`，并提供 `success_rate` / `average_response_time` 属性。

### 2.6 CacheEntry（缓存条目）
| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| key | str | - | 缓存键 |
| response | LLMResponse | - | 缓存的响应 |
| timestamp | datetime | - | 入缓存时间 |
| ttl | int | `3600` | 生存时间（秒） |

主要方法：`is_expired()` / `to_dict()`。

## 3. 接口设计

> 参考实现（以代码为准）：
> - `rvv_intrinsics_optimizer/llm/client.py`
> - `rvv_intrinsics_optimizer/llm/openai_compatible.py`
> - `rvv_intrinsics_optimizer/llm/processors.py`

### 3.1 LLMClient（核心管理器）

LLMClient 提供异步接口，内部组合：
- Provider：`OpenAICompatibleProvider`（负责 HTTP 请求与重试）
- Processor：`ResponseProcessor`（负责响应清洗与质量评估）
- Cache：`OrderedDict`（LRU + TTL）
- Stats：`RequestStats`（请求统计）

**公共方法**
| 方法 | 签名 | 说明 |
|------|------|------|
| __init__ | `def __init__(self, config_manager)` | 读取 `llm.*` 与 `llm.cache.*` 配置并初始化 Provider |
| __aenter__ / __aexit__ | `async def __aenter__(self)` / `async def __aexit__(...)` | 代理 Provider 的异步资源管理 |
| generate | `async def generate(self, prompt: str, **kwargs) -> LLMResponse` | 单条生成：缓存命中直接返回；未命中则调用 Provider 并做响应处理与统计 |
| generate_batch | `async def generate_batch(self, prompts: List[str], **kwargs) -> List[LLMResponse]` | 批量生成：对每条 prompt 做缓存判定，未命中部分交给 Provider 批量生成 |
| refresh_config | `def refresh_config(self)` | 调用 `config_manager.refresh_config()` 后重建 Provider |
| get_provider_status | `def get_provider_status(self) -> Dict[str, Any]` | 返回 provider/model/config/stats/cache 等摘要信息 |
| get_stats | `def get_stats(self) -> Dict[str, Any]` | 统计信息（`RequestStats.to_dict()`） |
| reset_stats | `def reset_stats(self)` | 重置统计 |
| clear_cache | `def clear_cache(self)` | 清空缓存 |
| get_cache_info | `def get_cache_info(self) -> Dict[str, Any]` | 缓存条目、过期数、命中率（简化计算） |
| set_cache_config | `def set_cache_config(self, enabled: bool = None, size_limit: int = None, ttl: int = None)` | 运行时调整缓存开关/容量/TTL |
| estimate_cost | `def estimate_cost(self, prompt: str, **kwargs) -> Dict[str, Any]` | 基于 token 估算成本（定价取 Provider 的 `ModelInfo.pricing`） |
| health_check | `async def health_check(self) -> Dict[str, Any]` | 发送短 prompt 做可用性检查 |

**关键行为约定**
- 缓存仅在 `cache_enabled=True` 且 `response.success=True` 时写入。
- 响应处理失败（`ProcessingError`）会被捕获并打印告警，不会中断请求返回。

### 3.2 OpenAICompatibleProvider（OpenAI 兼容提供商）

**公共方法**
| 方法 | 签名 | 说明 |
|------|------|------|
| __init__ | `def __init__(self, config: ProviderConfig)` | 校验配置并初始化 Provider |
| __aenter__ / __aexit__ | `async def __aenter__(self)` / `async def __aexit__(...)` | 创建/关闭 aiohttp 会话 |
| close | `async def close(self)` | 显式关闭会话 |
| generate | `async def generate(self, prompt: str, **kwargs) -> LLMResponse` | 单条生成（内置重试与指数退避） |
| generate_batch | `async def generate_batch(self, prompts: List[str], **kwargs) -> List[LLMResponse]` | 并发批量生成 |
| create_cache_key | `def create_cache_key(self, prompt: str, **kwargs) -> str` | 生成 prompt+参数 的缓存键 |
| estimate_tokens | `def estimate_tokens(self, text: str) -> int` | 粗略估算 token |
| get_model_info | `def get_model_info(self) -> ModelInfo` | 推断当前模型能力信息 |
| get_config_summary | `def get_config_summary(self) -> Dict[str, Any]` | 配置摘要（隐藏 API key） |

### 3.3 ResponseProcessor（响应处理器）

> 参考实现：`rvv_intrinsics_optimizer/llm/processors.py`

`ResponseProcessor` 负责从文本中提取/清洗代码，并给出 RVV 相关的质量评估。

**公共方法**
| 方法 | 签名 | 说明 |
|------|------|------|
| process_response | `def process_response(self, response: LLMResponse) -> LLMResponse` | 提取代码并重构内容，同时在 `response.metadata["code_quality"]` 中写入评估结果 |
| extract_function_signature | `def extract_function_signature(self, code: str) -> Optional[Dict[str, Any]]` | 从代码中解析函数签名（返回类型/参数等） |

## 4. 配置格式

### 4.1 config.yaml 中的 LLM 配置

```yaml
llm:
  base_url: "https://api.siliconflow.cn/v1"
  api_key: "${LLM_API_KEY}"
  model: "Qwen/Qwen2.5-Coder-7B-Instruct"
  timeout: 300
  max_retries: 3
  retry_delay: 2

  # 生成参数
  generation:
    max_tokens: 8000
    temperature: 0.1

  # 缓存配置
  cache:
    enabled: true
    size_limit: 100
    ttl: 3600  # 秒
```

### 4.2 必填配置项

| 配置路径 | 类型 | 说明 |
|---------|------|------|
| llm.base_url | string | API 基础 URL |
| llm.api_key | string | API 密钥（支持环境变量） |
| llm.model | string | 默认模型名称 |
| llm.timeout | int | 请求超时时间（秒） |
| llm.max_retries | int | 最大重试次数 |
| llm.generation | dict | 生成参数 |
| llm.cache.enabled | bool | 是否启用缓存 |
| llm.cache.size_limit | int | 缓存条目数量限制 |
| llm.cache.ttl | int | 缓存生存时间（秒） |

## 5. 重试策略

### 5.1 可重试的错误
- 速率限制 (429)
- 服务器错误 (500, 502, 503, 504)
- 网络超时
- 连接错误

### 5.2 不可重试的错误
- 认证错误 (401)
- 权限错误 (403)
- 请求格式错误 (400)
- 模型不存在 (404)

### 5.3 重试逻辑（指数退避）

```python
# 重试逻辑位于 OpenAICompatibleProvider.generate（Provider 层负责网络请求与重试）
for attempt in range(max_retries + 1):
    try:
        response = await make_request_and_parse()
        return response
    except (NetworkError, TimeoutError, InvalidResponseError) as e:
        if attempt == max_retries:
            break
        await asyncio.sleep(retry_delay * (2 ** attempt))  # 指数退避
    except (AuthenticationError, TokenLimitError) as e:
        # 认证 / token 限制不重试，直接返回失败响应
        return failure_response(str(e))

# 重试耗尽，返回失败响应（success=False）
return failure_response(f"重试{max_retries}次后仍然失败: {last_error}")
```

## 6. 使用示例

### 6.1 基本使用

```python
import asyncio

from config.settings import ConfigManager
from llm.client import LLMClient

async def main() -> None:
    # 初始化
    config = ConfigManager()
    llm_client = LLMClient(config)

    # 使用异步上下文管理器
    async with llm_client:
        # 简单调用
        response = await llm_client.generate(
            prompt="优化以下代码以使用 RVV 向量指令...",
            max_tokens=4096,
            temperature=0.1,
        )

        if response.success:
            print(response.content)
        else:
            print(f"错误: {response.error}")

if __name__ == "__main__":
    asyncio.run(main())
```

### 6.2 批量生成

```python
import asyncio

from config.settings import ConfigManager
from llm.client import LLMClient

async def main() -> None:
    config = ConfigManager()
    llm_client = LLMClient(config)

    async with llm_client:
        prompts = [
            "优化函数 A...",
            "优化函数 B...",
            "优化函数 C...",
        ]

        responses = await llm_client.generate_batch(prompts)
        for i, response in enumerate(responses):
            if response.success:
                print(f"函数 {i+1} 优化完成")
            else:
                print(f"函数 {i+1} 失败: {response.error}")

if __name__ == "__main__":
    asyncio.run(main())
```

### 6.3 缓存管理

```python
# 获取缓存信息
cache_info = llm_client.get_cache_info()
print(f"缓存条目: {cache_info['total_entries']}")
print(f"命中率: {cache_info['hit_rate']:.1f}%")

# 清空缓存
llm_client.clear_cache()

# 修改缓存配置
llm_client.set_cache_config(enabled=True, size_limit=200, ttl=7200)
```

### 6.4 健康检查

```python
import asyncio

from config.settings import ConfigManager
from llm.client import LLMClient

async def main() -> None:
    config = ConfigManager()
    llm_client = LLMClient(config)

    async with llm_client:
        health = await llm_client.health_check()

    if health.get("healthy"):
        print(f"LLM 服务正常，响应时间: {health['response_time']:.2f}s")
    else:
        print(f"LLM 服务异常: {health.get('error')}")

if __name__ == "__main__":
    asyncio.run(main())
```

## 7. 异常处理

### 7.1 异常类（与 shared.exceptions 对齐）

```python
class LLMException(Exception):
    """LLM 相关错误基类"""
    pass


class ConfigurationError(LLMException):
    """配置错误"""
    pass


class CacheError(LLMException):
    """缓存错误"""
    pass


class RetryExhaustedError(LLMException):
    """重试耗尽错误"""
    pass


class ProcessingError(LLMException):
    """响应处理错误"""
    pass
```

## 8. 从原项目复用

可从 `rvv_intrinsics_optimizer/llm/` 复用：
- `client.py`: LLMClient 核心管理器
- `models.py`: 数据模型定义
- `openai_compatible.py`: OpenAI 兼容提供商
- `processors.py`: 响应处理器

**简化改动**：
- 移除 Anthropic 客户端（仅使用 OpenAI 兼容接口）
- 移除工厂模式（直接使用 LLMClient）

## 9. 文件结构

```
llm/
├── __init__.py              # 导出 LLMClient
├── models.py                # 数据模型定义
├── client.py                # LLMClient 核心管理器
├── openai_compatible.py     # OpenAI 兼容提供商
└── processors.py            # 响应处理器
```

---

文档版本: 2.0
创建日期: 2026-02-06
更新日期: 2026-02-07
更新内容:
- 对齐参考实现（llm/client.py / llm/models.py）
- 完善数据模型定义（LLMResponse / ProviderConfig / CacheEntry / RequestStats）
- 添加缓存机制说明
- 添加异步接口设计
- 添加配置格式说明
- 移除工厂模式，简化为单一 LLMClient
