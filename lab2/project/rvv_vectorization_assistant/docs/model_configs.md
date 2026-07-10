# 多模型测试：模型配置与调用规范

本文档总结了多模型对比实验中**每个模型的配置**与**统一调用方式**。目标是：一个全新的项目只要按本文档实现最小的“模型注册表 + 两种 API 适配器”，就能复现同样的模型调用。

---

## 1. 目录与入口（本仓库）

- 多模型对比脚本：
  - `results/model_comparison/run_open_source_models.py`：开源模型（SiliconFlow，`chat_completions`）
  - `results/model_comparison/run_closed_source_models.py`：闭源模型（通过 OpenAI 兼容网关，部分模型用 `responses`）
  - `results/model_comparison/run_closed_source_two_models.py`：闭源双模型（Claude + GPT），**显式写死每个模型配置**
- LLM 配置文件（被上述脚本动态改写 `llm.*` 字段）：
  - `src/rvv_optimizer/config/optimizer_config.yaml`
- 两类 API 客户端实现（可直接照抄到新项目）：
  - `src/rvv_optimizer/llms/base.py`：`chat_completions`（OpenAI Python SDK 的 `chat.completions.create`）
  - `src/rvv_optimizer/llms/responses_adapter.py`：`responses`（HTTP `POST {base_url}/responses` + SSE）

---

## 2. 统一配置结构（建议新项目采用）

新项目建议用一个“模型注册表”（YAML/JSON 均可），每个模型一条记录，字段与本仓库一致：

```yaml
models:
  - id: gpt-5
    provider: openai_compatible
    api_format: responses            # chat_completions | responses
    base_url: https://api.tabcode.cc/openai
    model: gpt-5
    api_key_env: PACKY_API_KEY
    default_params:
      temperature: 0.1
      max_tokens: 8000
      timeout: 3600
      reasoning_effort: xhigh        # 仅 responses 使用
```

字段含义对齐本仓库的 `LLMConfig`（见 `src/rvv_optimizer/config/base.py`）：

- `model`：API 里传的模型名（有些“结果标签”会与实际调用模型不同，见第 4 节）
- `base_url`：**必须包含** `/v1`（本仓库约定），例如 `https://api.siliconflow.cn/v1`
  - 注：不同网关的路径约定可能不同；例如本仓库 `gpt-5/claude` 的 Tabcode 网关使用 `https://api.tabcode.cc/openai` / `https://api.tabcode.cc/claude`（不带 `/v1`）。
- `api_key_env`：环境变量名（不要把 key 写进仓库）
- `api_format`：
  - `chat_completions`：OpenAI Chat Completions 兼容
  - `responses`：OpenAI Responses API 兼容
- `default_params`：如 `temperature/max_tokens/timeout`；`responses` 额外支持 `reasoning_effort`

---

## 3. 统一调用接口（建议新项目实现的最小 API）

建议新项目实现一个统一函数：

```python
def invoke(model_cfg, system_prompt: str, user_prompt: str) -> str:
    ...
```

并在内部按 `api_format` 分流：

### 3.1 `chat_completions`（OpenAI Python SDK）

对齐本仓库 `src/rvv_optimizer/llms/base.py`：

- Endpoint：`POST {base_url}/chat/completions`（由 OpenAI SDK 组合）
- 请求形态：`messages=[{"role":"system","content":...},{"role":"user","content":...}]`
- 关键参数：`model`, `temperature`, `max_tokens`, `timeout`

### 3.2 `responses`（HTTP + SSE）

对齐本仓库 `src/rvv_optimizer/llms/responses_adapter.py`：

- Endpoint：`POST {base_url}/responses`
- Headers：`Authorization: Bearer <API_KEY>`，`Content-Type: application/json`
- Payload 关键字段（本仓库实现）：
  - `model`
  - `instructions`（system prompt）
  - `input`: `[{ "type":"message","role":"user","content": user_prompt }]`
  - `stream: true`
  - `max_output_tokens`（由 `max_tokens` 映射）
  - `reasoning: {"effort": "low|medium|high|xhigh"}`（可选）
- 返回：SSE 事件流，本仓库解析 `response.output_text.delta` / `response.output_text.done` 得到最终文本

---

## 4. 本仓库“模型注册表”（按实验脚本的真实配置整理）

说明：

- **结果标签（label）**：用于文件夹命名/CSV 汇总/进度文件名（例如 `results/model_comparison/progress/gpt-5.json`）
- **实际调用模型（model）**：发给 API 的 `model` 参数（可能与 label 不同）

### 4.1 开源模型（SiliconFlow，`chat_completions`）

来源：`results/model_comparison/run_open_source_models.py`

公共配置（所有开源模型相同）：

- `base_url`: `https://api.siliconflow.cn/v1`
- `api_key_env`: `SILICONFLOW_API_KEY`
- `api_format`: `chat_completions`

模型列表（`model` 直接等于下表的“实际调用模型”）：

| 结果标签（label / slug）                     | 实际调用模型（model）                        |
| -------------------------------------------- | -------------------------------------------- |
| `qwen_qwen2.5-coder-7b-instruct`           | `Qwen/Qwen2.5-Coder-7B-Instruct`           |
| `qwen_qwen2.5-coder-32b-instruct`          | `Qwen/Qwen2.5-Coder-32B-Instruct`          |
| `deepseek-ai_deepseek-r1-distill-qwen-14b` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` |
| （脚本配置但未必跑过）`deepseek-v3.2`      | `deepseek-ai/DeepSeek-V3.2`                |

### 4.2 闭源模型（双模型脚本：Claude + GPT）

来源：`results/model_comparison/run_closed_source_two_models.py`

| 结果标签（name）     | 实际调用模型（model）         | base_url                             | api_format           | api_key_env       |
| -------------------- | ----------------------------- | ------------------------------------ | -------------------- | ----------------- |
| `claude-haiku-4-5` | `claude-haiku-4-5-20251001` | `https://api.tabcode.cc/claude`    | `chat_completions` | `PACKY_API_KEY` |
| `gpt-5`            | `gpt-5`                     | `https://api.tabcode.cc/openai`    | `responses`        | `PACKY_API_KEY` |

> 注：该脚本把每个模型的 `base_url/api_format/api_key_env` 写死在 `CLOSED_SOURCE_MODELS` 里，因此是“最可复现”的配置来源。

### 4.3 闭源模型（多模型脚本：带 gpt-5 override）

来源：`results/model_comparison/run_closed_source_models.py`

该脚本的特点是：只保证更新 `llm.model`，其余字段默认沿用 `src/rvv_optimizer/config/optimizer_config.yaml` 里原始值；只有 `gpt-5` label 有 override。

当前 override（脚本内 `MODEL_OVERRIDES`）：

| 结果标签（label） | 实际调用模型（model） | base_url                            | api_format    | api_key_env     |
| ----------------- | --------------------- | ----------------------------------- | ------------- | --------------- |
| `gpt-5`         | `gpt-5.2-codex`     | `https://api.tabcode.cc/openai`    | `responses` | `PACKY_API_KEY` |

脚本里还列了这些 label（`CLOSED_SOURCE_MODELS`），但没有各自的独立 override：

- `claude-haiku-4-5-20251001`
- `gemini-3-flash-preview`

如果要在新项目中稳定复现，建议**像 4.2 一样为每个闭源模型显式写完整配置**（至少 `base_url/api_format/api_key_env/model` 四个字段都不要依赖“默认值”）。

---

## 5. 环境变量（本仓库出现过的 key 名称）

以下仅列出变量名（不要提交真实 key）：

- `SILICONFLOW_API_KEY`：SiliconFlow（开源模型）
- `PACKY_API_KEY`：Tabcode 网关（用于 GPT 与 Claude）
- `CRS_OAI_KEY`：历史遗留的 OpenAI 兼容网关 key（当前 presets 默认不再使用；如你有旧网关可自行在本文件或 `llm/model_presets.py` 中配置）

---

## 6. 新项目落地清单（最小实现）

1. 复制本文第 2 节的模型注册表结构（建议 YAML）。
2. 实现两种调用适配器：
   - `chat_completions`：直接用 `openai>=1.0.0`，传 `base_url` 与 `model`
   - `responses`：按第 3.2 节实现 `POST {base_url}/responses` + SSE 解析
3. 实现统一入口 `invoke(model_cfg, system_prompt, user_prompt)` 并加上：
   - API key 缺失时直接报错（不要 silent fallback）
   - 429/限流重试（本仓库是固定等待重试；参考 `src/rvv_optimizer/llms/base.py` 与 `src/rvv_optimizer/llms/responses_adapter.py`）
