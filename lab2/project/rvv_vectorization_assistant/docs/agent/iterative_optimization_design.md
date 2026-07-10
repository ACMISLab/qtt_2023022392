# 迭代优化方案设计文档

> 创建日期: 2026-02-11
> 状态: **已实现（Phase 6），后续将迁移到 Suite-Based Validation V2**

## 一、问题背景

当前项目在函数测试时存在以下问题：

1. **语义不一致**：只是简单重新生成，没有分析原因
2. **性能不达标**：没有迭代优化机制

## 二、解决方案概述

采用**增量式历史总结**的迭代优化机制：

- 每次失败后调用 LLM 分析原因
- 提取简洁的教训摘要并累积保存
- 下次迭代时输入：上一次详细分析 + 累积的历史教训

### 核心设计原则

1. **不需要单独的反馈分析器**：直接使用 LLM 进行分析
2. **增量式历史总结**：避免 token 爆炸，只保存简洁教训
3. **避免重复错误**：累积历史教训，每次迭代都参考

## 三、整体架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         增量式历史总结机制                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  第1次失败后:                                                                │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │ 输入: 第1次失败的完整信息（代码、错误、分析）                             ││
│  │ 输出: lesson_1 = "简洁的教训摘要（50-100字）"                            ││
│  │ 保存: accumulated_lessons = [lesson_1]                                  ││
│  └─────────────────────────────────────────────────────────────────────────┘│
│                                                                              │
│  第2次失败后:                                                                │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │ 输入: 第2次失败的完整信息 + accumulated_lessons                          ││
│  │ 输出: lesson_2 = "简洁的教训摘要（50-100字）"                            ││
│  │ 保存: accumulated_lessons = [lesson_1, lesson_2]                        ││
│  └─────────────────────────────────────────────────────────────────────────┘│
│                                                                              │
│  第N次优化时:                                                                │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │ 代码生成输入:                                                            ││
│  │   - 原始代码                                                             ││
│  │   - 第N-1次失败的分析结果（详细）                                        ││
│  │   - accumulated_lessons（简洁的历史教训列表）                            ││
│  └─────────────────────────────────────────────────────────────────────────┘│
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 四、Prompt 模板设计（4个）

### 4.1 语义分析模板 (`semantic_analysis.toml`)

| 项目 | 内容 |
|------|------|
| **文件路径** | `prompts/templates/optimization/semantic_analysis.toml` |
| **用途** | 分析 checksum 不匹配的原因 |
| **调用时机** | 语义验证失败时 |

**输入参数**：

| 参数名 | 类型 | 必需 | 说明 |
|--------|------|------|------|
| `original_code` | string | ✅ | 原始函数代码 |
| `failed_code` | string | ✅ | 失败的优化代码 |
| `checksum_original` | float | ✅ | 原始代码的 checksum |
| `checksum_optimized` | float | ✅ | 优化代码的 checksum |
| `relative_error` | float | ✅ | 相对误差 |
| `compile_output` | string | ❌ | 编译输出信息 |
| `execution_output` | string | ❌ | 执行输出信息 |

**输出格式**：

```
### 错误类型
[浮点累加顺序问题 / 边界处理错误 / 循环依赖破坏 / ...]

### 错误定位
[具体指出问题代码位置和原因]

### 修复建议
[具体的修复方案]

### 关键修复点
- [修复点1]
- [修复点2]
```

---

### 4.2 性能分析模板 (`performance_analysis.toml`)

| 项目 | 内容 |
|------|------|
| **文件路径** | `prompts/templates/optimization/performance_analysis.toml` |
| **用途** | 分析性能瓶颈并给出优化建议 |
| **调用时机** | 性能不达标时 |

**输入参数**：

| 参数名 | 类型 | 必需 | 说明 |
|--------|------|------|------|
| `current_code` | string | ✅ | 当前优化代码 |
| `current_speedup` | float | ✅ | 当前加速比 |
| `target_speedup` | float | ✅ | 目标加速比 |
| `baseline_time_ns` | float | ✅ | 基准耗时（纳秒） |
| `optimized_time_ns` | float | ✅ | 优化后耗时（纳秒） |
| `assembly_code` | string | ❌ | 汇编代码 |
| `vector_instruction_count` | int | ❌ | 向量指令数量 |

**输出格式**：

```
### 性能瓶颈分析
[分析当前代码的性能瓶颈]

### 优化方向
1. [优化方向1]
2. [优化方向2]

### 具体优化建议
- [建议1]
- [建议2]

### 预期改进
[预期能达到的加速比]
```

---

### 4.3 教训提取模板 (`lesson_extraction.toml`)

| 项目 | 内容 |
|------|------|
| **文件路径** | `prompts/templates/optimization/lesson_extraction.toml` |
| **用途** | 从失败中提取简洁的教训摘要 |
| **调用时机** | 每次失败后 |

**输入参数**：

| 参数名 | 类型 | 必需 | 说明 |
|--------|------|------|------|
| `iteration` | int | ✅ | 当前迭代次数 |
| `failure_type` | string | ✅ | `semantic` 或 `performance` |
| `analysis_result` | string | ✅ | 当前失败的详细分析结果 |
| `code_snippet` | string | ✅ | 失败代码的关键片段（前300字符） |

**输出格式**（约50-100字）：

```
### 第N次优化教训
- 尝试方法: [简述尝试了什么优化方法]
- 失败原因: [简述为什么失败]
- 避免事项: [下次必须避免的具体做法]
```

---

### 4.4 向量化优化模板 (`vectorization_optimization.toml`) - 修改

| 项目 | 内容 |
|------|------|
| **文件路径** | `prompts/templates/optimization/vectorization_optimization.toml` |
| **修改内容** | 增加迭代相关的可选参数 |

**新增可选参数**：

| 参数名 | 类型 | 说明 |
|--------|------|------|
| `current_analysis` | string | 上一次失败的详细分析结果 |
| `accumulated_lessons` | string | 累积的历史教训列表 |

## 五、数据结构设计

### 5.1 优化历史记录

```python
@dataclass
class OptimizationHistory:
    """优化历史 - 轻量级"""
    function_name: str                  # 函数名
    accumulated_lessons: List[str]      # 简洁的教训摘要列表
    current_iteration: int              # 当前迭代次数
    last_analysis: Optional[str]        # 上一次的详细分析结果
    last_failure_type: Optional[str]    # 上一次失败类型

    def add_lesson(self, lesson: str, analysis: str, failure_type: str):
        """添加教训摘要"""
        self.accumulated_lessons.append(lesson)
        self.last_analysis = analysis
        self.last_failure_type = failure_type
        self.current_iteration += 1

    def get_lessons_text(self) -> str:
        """获取格式化的教训文本"""
        if not self.accumulated_lessons:
            return ""
        return "\n\n".join(self.accumulated_lessons)
```

## 六、迭代流程设计

### 6.1 流程图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              迭代优化主流程                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│                         ┌──────────────┐                                    │
│                         │   开始优化    │                                    │
│                         └──────┬───────┘                                    │
│                                │                                             │
│                                ▼                                             │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │                        代码生成阶段                                      ││
│  │  输入:                                                                  ││
│  │    - original_code（原始代码）                                          ││
│  │    - vectorization_report（编译器报告）                                 ││
│  │    - knowledge_guidance（知识库指导）                                   ││
│  │    - current_analysis（上次分析，迭代时）                               ││
│  │    - accumulated_lessons（历史教训，迭代时）                            ││
│  │  输出: optimized_code                                                   ││
│  └─────────────────────────────────────────────────────────────────────────┘│
│                                │                                             │
│                                ▼                                             │
│                         ┌──────────────┐                                    │
│                         │   语义验证    │                                    │
│                         └──────┬───────┘                                    │
│                                │                                             │
│                    ┌───────────┴───────────┐                                │
│                    │                       │                                 │
│                    ▼                       ▼                                 │
│             ┌──────────┐            ┌──────────┐                            │
│             │ 语义通过  │            │ 语义失败  │                            │
│             └────┬─────┘            └────┬─────┘                            │
│                  │                       │                                   │
│                  ▼                       ▼                                   │
│           ┌──────────┐            ┌──────────────┐                          │
│           │ 性能测试  │            │ 语义分析(LLM) │                          │
│           └────┬─────┘            └──────┬───────┘                          │
│                │                         │                                   │
│       ┌────────┴────────┐                ▼                                   │
│       │                 │          ┌──────────────┐                          │
│       ▼                 ▼          │ 教训提取(LLM) │                          │
│ ┌──────────┐     ┌──────────┐      └──────┬───────┘                          │
│ │ 性能达标  │     │ 性能不达标│             │                                   │
│ └────┬─────┘     └────┬─────┘             │                                   │
│      │                │                   │                                   │
│      ▼                ▼                   │                                   │
│ ┌──────────┐   ┌──────────────┐           │                                   │
│ │   完成    │   │ 性能分析(LLM) │           │                                   │
│ └──────────┘   └──────┬───────┘           │                                   │
│                       │                   │                                   │
│                       ▼                   │                                   │
│                ┌──────────────┐           │                                   │
│                │ 教训提取(LLM) │           │                                   │
│                └──────┬───────┘           │                                   │
│                       │                   │                                   │
│                       └─────────┬─────────┘                                   │
│                                 │                                             │
│                                 ▼                                             │
│                          ┌──────────────┐                                    │
│                          │ 检查迭代次数  │                                    │
│                          └──────┬───────┘                                    │
│                                 │                                             │
│                    ┌────────────┴────────────┐                               │
│                    │                         │                                │
│                    ▼                         ▼                                │
│             ┌──────────────┐          ┌──────────┐                           │
│             │ 未达最大次数  │          │ 达到上限  │                           │
│             └──────┬───────┘          └────┬─────┘                           │
│                    │                       │                                  │
│                    │                       ▼                                  │
│                    │                 ┌──────────┐                            │
│                    │                 │   失败    │                            │
│                    │                 └──────────┘                            │
│                    │                                                         │
│                    └──────────────────────┐                                  │
│                                           │                                  │
│                                           ▼                                  │
│                                    返回代码生成阶段                           │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 6.2 单次迭代详细步骤

**第 N 次迭代失败后**：

| 步骤 | 操作 | 模板 | 输入 | 输出 |
|------|------|------|------|------|
| 1 | 分析失败原因 | `semantic_analysis` 或 `performance_analysis` | 当前失败的完整信息 | `current_analysis`（详细分析） |
| 2 | 提取教训摘要 | `lesson_extraction` | `iteration`, `failure_type`, `analysis_result`, `code_snippet` | `lesson_N`（简洁摘要） |
| 3 | 累积保存 | - | - | `accumulated_lessons.append(lesson_N)` |
| 4 | 重新生成代码 | `vectorization_optimization` | 原始代码 + `current_analysis` + `accumulated_lessons` | 新的优化代码 |

## 七、LLM 调用汇总

| 调用场景 | 模板 | 输入 | 输出 |
|----------|------|------|------|
| 初始代码生成 | `vectorization_optimization` | 原始代码、编译报告、知识库指导 | 优化代码 |
| 语义失败分析 | `semantic_analysis` | 原始代码、失败代码、checksum 信息 | 详细分析（200-500字） |
| 性能不达标分析 | `performance_analysis` | 当前代码、性能指标 | 详细分析（200-500字） |
| 教训提取 | `lesson_extraction` | 迭代次数、失败类型、分析结果、代码片段 | 简洁摘要（50-100字） |
| 迭代代码生成 | `vectorization_optimization` | 原始代码 + 上次分析 + 历史教训 | 改进后的代码 |

## 八、文件变更清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `prompts/templates/optimization/semantic_analysis.toml` | **新建** | 语义分析模板 |
| `prompts/templates/optimization/performance_analysis.toml` | **新建** | 性能分析模板 |
| `prompts/templates/optimization/lesson_extraction.toml` | **新建** | 教训提取模板 |
| `prompts/templates/optimization/vectorization_optimization.toml` | **修改** | 增加 `current_analysis`、`accumulated_lessons` 参数 |
| `shared/models.py` | **修改** | 添加 `OptimizationHistory` 数据结构 |
| `orchestration/vectorization_state_machine.py` | **修改** | 增加 `SEMANTIC_ANALYSIS`、`PERFORMANCE_ANALYSIS` 阶段 |
| `orchestration/vectorization_executor.py` | **修改** | 实现迭代优化逻辑 |

## 九、Token 消耗估算

假设最大迭代 5 次：

| 内容 | 估算 Token |
|------|------------|
| 原始代码 | ~200-500 |
| 编译器报告 | ~200-300 |
| 知识库指导 | ~300-500 |
| 上一次详细分析 | ~200-500 |
| 累积教训（5条 × 100字） | ~500 |
| 模板固定文本 | ~500 |
| **总计** | **~2000-2800** |

## 十、参考资源

本方案参考了以下研究：

| 论文/项目 | 核心思想 | 链接 |
|-----------|----------|------|
| Self-Refine | 迭代自我反馈优化 | [selfrefine.info](https://selfrefine.info/) |
| RLEF | 执行反馈强化学习 | [arXiv:2410.02089](https://arxiv.org/abs/2410.02089) |
| EffiLearner | 代码效率自优化 | [arXiv:2405.15189](https://arxiv.org/abs/2405.15189) |
| RefineCoder | 自适应批评精炼 | [HuggingFace](https://huggingface.co/papers/2502.09183) |
| LLM-Vectorizer | 向量化代码验证 | [Microsoft Research](https://www.microsoft.com/en-us/research/publication/llm-vectorizer-llm-based-verified-loop-vectorizer/) |

## 十一、实现状态

- [x] 方案设计完成
- [x] Prompt 模板创建 (`semantic_analysis.toml` 已存在, 新建 `performance_analysis.toml`, `lesson_extraction.toml`)
- [x] 数据结构实现 (`OptimizationHistory` in `shared/models.py`)
- [x] 状态机扩展 (`SEMANTIC_ANALYSIS`, `PERFORMANCE_ANALYSIS`, `LESSON_EXTRACTION` stages)
- [x] 执行器修改 (3 new methods + updated `_build_optimization_prompt`)
- [ ] 测试验证
