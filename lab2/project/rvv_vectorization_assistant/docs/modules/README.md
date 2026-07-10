# 模块设计文档索引

## 概述

本项目采用模块化设计，共8个核心模块。各模块职责清晰，依赖关系明确。

## 模块列表

| 序号 | 模块名 | 文档 | 职责 | 状态 |
|------|--------|------|------|------|
| 1 | config | [01_config.md](01_config.md) | 配置管理 | 待实现 |
| 2 | input_parser | [02_input_parser.md](02_input_parser.md) | 输入解析 | 待实现 |
| 3 | analyzer | [03_analyzer.md](03_analyzer.md) | 向量化分析 | 待实现 |
| 4 | optimizer | [04_optimizer.md](04_optimizer.md) | 代码优化 | 待实现 |
| 5 | validator | [05_validator.md](05_validator.md) | 验证测试 | 待实现 |
| 6 | orchestrator | [06_orchestrator.md](06_orchestrator.md) | 流程编排 | 待实现 |
| 7 | llm | [07_llm.md](07_llm.md) | LLM客户端 | 待实现 |
| 8 | utils | [08_utils.md](08_utils.md) | 通用工具 | 待实现 |

## 依赖关系图

```
                    ┌─────────┐
                    │  utils  │
                    └────┬────┘
                         │
        ┌────────────────┼────────────────┐
        │                │                │
        ▼                ▼                ▼
   ┌─────────┐     ┌─────────┐     ┌─────────┐
   │ config  │     │   llm   │     │ (其他)  │
   └────┬────┘     └────┬────┘     └─────────┘
        │               │
        │    ┌──────────┼──────────┐
        │    │          │          │
        ▼    ▼          ▼          │
   ┌────────────┐  ┌───────────┐   │
   │input_parser│  │ optimizer │   │
   └─────┬──────┘  └─────┬─────┘   │
         │               │         │
         │    ┌──────────┘         │
         │    │                    │
         ▼    ▼                    ▼
    ┌──────────┐            ┌───────────┐
    │ analyzer │            │ validator │
    └────┬─────┘            └─────┬─────┘
         │                        │
         └──────────┬─────────────┘
                    │
                    ▼
            ┌──────────────┐
            │ orchestrator │
            └──────────────┘
```

## 实现顺序

建议按以下顺序实现模块（从底层到顶层）：

1. **utils** - 基础工具，无依赖
2. **config** - 配置管理，依赖 utils
3. **llm** - LLM客户端，依赖 config
4. **input_parser** - 输入解析，依赖 config
5. **analyzer** - 向量化分析，依赖 config, input_parser
6. **optimizer** - 代码优化，依赖 config, analyzer, llm
7. **validator** - 验证测试，依赖 config, input_parser
8. **orchestrator** - 流程编排，依赖所有模块

## 从原项目复用的代码

| 新模块 | 原项目文件 | 复用内容 |
|--------|------------|----------|
| config | config/settings.py | 配置加载逻辑 |
| input_parser | info/ast_processor.py | 函数提取逻辑 |
| analyzer | info/compiler_manager.py, info/assembly_analyzer.py | 编译和汇编分析 |
| optimizer | knowledge/*, prompts/* | 知识库和提示词 |
| validator | validation/execution_engine.py | 执行引擎 |
| orchestrator | orchestration/vectorization_orchestrator.py | 编排逻辑 |
| llm | llm/client.py | LLM客户端 |
| utils | orchestration/utils.py | 工具函数 |

## 任务追踪

每个模块实现时需创建对应的任务文档：`.tasks/task_<模块名>.md`

---

文档版本: 1.0
创建日期: 2026-02-06
