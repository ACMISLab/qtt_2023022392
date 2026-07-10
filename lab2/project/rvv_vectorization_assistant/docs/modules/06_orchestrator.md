# 模块设计文档 - orchestrator（流程编排）

## 1. 模块概述

### 1.1 职责
- 管理向量化优化的完整流程
- 协调分析、优化、验证各模块
- 控制迭代优化循环
- 管理状态和中间结果

### 1.2 依赖
- config: 配置管理
- analyzer: 向量化分析
- optimizer: 优化生成
- validator: 语义验证和性能测试
- llm: LLM 调用

### 1.3 设计原则
- **简化流程**: 分析 → 优化 → 验证 → 迭代
- **状态管理**: 跟踪每个阶段的状态和结果
- **迭代控制**: 支持多轮优化直到达到目标加速比

## 2. 简化工作流程

### 2.1 核心流程

```
输入阶段
  └─ 选择/导入测试函数
  └─ 加载函数配置和测试数据

分析阶段
  └─ 编译分析（获取向量化报告）
  └─ 识别向量化失败原因

优化阶段
  └─ 知识库查询（RVV intrinsics）
  └─ LLM 生成优化代码

验证阶段（TSVC 风格）
  └─ 语义验证（checksum 比较）
  └─ 性能测试（预热 + 多次运行）

迭代决策
  └─ speedup >= target_speedup? → 输出结果
  └─ iterations < max_iterations? → 继续优化
  └─ 否则 → 输出当前最佳结果
```

### 2.2 与原项目的区别

| 原项目（rvv_intrinsics_optimizer） | 简化版（rvv_vectorization_assistant） |
|----------------------------------|-------------------------------------|
| 阶段1：AST 分析 | ✗ 跳过 |
| 阶段2：RVV 识别 | ✗ 跳过 |
| 阶段3：独立函数生成 | ✗ 跳过（输入已是完整函数） |
| 阶段4：向量化分析 | ✓ 保留（分析阶段） |
| 阶段5：知识库查询 | ✓ 保留（优化阶段） |
| 六阶段验证 | ✗ 简化为 TSVC checksum 验证 |

## 3. 数据模型

### 3.1 编排状态

```python
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum
from datetime import datetime


class PipelineStage(Enum):
    """流程阶段"""
    INIT = "init"
    ANALYSIS = "analysis"
    OPTIMIZATION = "optimization"
    VALIDATION = "validation"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class StageResult:
    """阶段结果"""
    stage: PipelineStage
    success: bool
    execution_time: float = 0.0
    error_message: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineState:
    """流程状态"""
    current_stage: PipelineStage = PipelineStage.INIT
    iteration: int = 0
    stage_results: List[StageResult] = field(default_factory=list)
    best_result: Optional[Dict[str, Any]] = None
    best_speedup: float = 0.0
```

### 3.2 编排配置

```python
@dataclass
class OrchestratorConfig:
    """编排器配置"""

    # 迭代控制
    max_iterations: int = 3
    target_speedup: float = 1.2

    # 超时设置
    stage_timeout: int = 300
    total_timeout: int = 1800

    # 中间结果
    save_intermediate_results: bool = True
    results_directory: str = "results"
```

### 3.3 流程结果

```python
@dataclass
class PipelineResult:
    """流程执行结果"""
    function_name: str
    success: bool

    # 最终代码
    original_code: str
    optimized_code: Optional[str] = None

    # 验证结果
    semantic_passed: bool = False
    performance_passed: bool = False
    final_speedup: float = 0.0

    # 迭代信息
    total_iterations: int = 0
    stage_results: List[StageResult] = field(default_factory=list)

    # 执行信息
    total_execution_time: float = 0.0
    error_message: Optional[str] = None
```

## 4. 接口设计

### 4.1 Orchestrator 类

```python
from typing import Optional
from pathlib import Path


class Orchestrator:
    """主编排器"""

    def __init__(
        self,
        config_manager=None,
        llm_manager=None,
    ) -> None:
        """
        初始化编排器。

        Args:
            config_manager: 配置管理器
            llm_manager: LLM 管理器
        """
        ...

    def run_pipeline(
        self,
        function_name: str,
        source_file: Path,
        test_init_func: str,
        test_checksum_func: str,
    ) -> PipelineResult:
        """
        执行完整优化流程。

        流程：
        1. 分析原始函数的向量化状态
        2. 使用知识库和 LLM 生成优化代码
        3. 执行 TSVC 风格验证（checksum + 性能）
        4. 若未达到目标加速比，迭代优化
        5. 返回最佳结果

        Args:
            function_name: 函数名
            source_file: 源文件路径
            test_init_func: 测试初始化函数
            test_checksum_func: checksum 函数

        Returns:
            流程执行结果
        """
        ...

    def get_state(self) -> PipelineState:
        """获取当前流程状态"""
        ...

    def reset(self) -> None:
        """重置流程状态"""
        ...
```

### 4.2 IterationController 类

```python
class IterationController:
    """迭代控制器"""

    def __init__(self, config: OrchestratorConfig) -> None:
        """初始化控制器"""
        ...

    def should_continue(
        self,
        current_iteration: int,
        current_speedup: float,
    ) -> bool:
        """
        判断是否继续迭代。

        条件：
        - 未达到目标加速比
        - 未超过最大迭代次数
        - 性能有提升（避免无效迭代）

        Args:
            current_iteration: 当前迭代次数
            current_speedup: 当前加速比

        Returns:
            是否继续迭代
        """
        ...

    def get_next_strategy(
        self,
        history: List[StageResult],
    ) -> Dict[str, Any]:
        """
        根据历史结果选择下一轮优化策略。

        Args:
            history: 历史结果列表

        Returns:
            优化策略参数
        """
        ...
```

## 5. 流程执行细节

### 5.1 分析阶段

```python
def _execute_analysis_stage(
    self,
    function_code: str,
    function_name: str,
) -> StageResult:
    """
    执行分析阶段。

    步骤：
    1. 使用 -fopt-info-vec 编译获取向量化报告
    2. 解析报告识别向量化失败原因
    3. 返回分析结果
    """
    ...
```

### 5.2 优化阶段

```python
def _execute_optimization_stage(
    self,
    function_code: str,
    function_name: str,
    analysis_result: Dict[str, Any],
) -> StageResult:
    """
    执行优化阶段。

    步骤：
    1. 查询知识库获取 RVV intrinsics 建议
    2. 构建优化 prompt
    3. 调用 LLM 生成优化代码
    4. 返回优化结果
    """
    ...
```

### 5.3 验证阶段

```python
def _execute_validation_stage(
    self,
    original_code: str,
    optimized_code: str,
    function_name: str,
    test_init_func: str,
    test_checksum_func: str,
) -> StageResult:
    """
    执行验证阶段（TSVC 风格）。

    步骤：
    1. 编译原始和优化代码
    2. 运行 checksum 测试比较语义
    3. 运行性能测试计算加速比
    4. 返回验证结果
    """
    ...
```

## 6. 配置参数

### 6.1 YAML 配置

```yaml
orchestration:
  # 迭代控制
  max_iterations: 3
  target_speedup: 1.2

  # 超时设置（秒）
  stage_timeout: 300
  total_timeout: 1800

  # 中间结果
  save_intermediate_results: true
  results_directory: "results"
```

### 6.2 配置说明

| 字段 | 类型 | 默认值 | 说明 |
|-----|------|--------|------|
| `max_iterations` | int | 3 | 最大优化迭代次数 |
| `target_speedup` | float | 1.2 | 目标加速比阈值 |
| `stage_timeout` | int | 300 | 单阶段超时（秒） |
| `total_timeout` | int | 1800 | 总超时（秒） |
| `save_intermediate_results` | bool | true | 是否保存中间结果 |
| `results_directory` | str | "results" | 结果保存目录 |

## 7. 使用示例

### 7.1 基本用法

```python
from pathlib import Path
from config import ConfigManager
from llm import LLMManager
from orchestrator import Orchestrator

# 初始化
config = ConfigManager()
llm = LLMManager(config)
orchestrator = Orchestrator(config, llm)

# 执行优化流程
result = orchestrator.run_pipeline(
    function_name="VectorL2SquaredDistance",
    source_file=Path("vector_functions/basic_compute_functions.c"),
    test_init_func="init_VectorL2SquaredDistance",
    test_checksum_func="checksum_VectorL2SquaredDistance",
)

# 检查结果
if result.success:
    print(f"优化成功，加速比: {result.final_speedup:.2f}x")
    print(f"优化代码:\n{result.optimized_code}")
else:
    print(f"优化失败: {result.error_message}")
```

### 7.2 批量处理

```python
from input_parser import FunctionLoader

loader = FunctionLoader()
functions = loader.list_builtin_functions()

results = []
for func_name in functions[:5]:  # 测试前5个函数
    info = loader.get_builtin_function_info(func_name)
    result = orchestrator.run_pipeline(
        function_name=func_name,
        source_file=Path(info["source_file"]),
        test_init_func=f"init_{func_name}",
        test_checksum_func=f"checksum_{func_name}",
    )
    results.append(result)

# 统计结果
success_count = sum(1 for r in results if r.success)
avg_speedup = sum(r.final_speedup for r in results) / len(results)
print(f"成功: {success_count}/{len(results)}, 平均加速比: {avg_speedup:.2f}x")
```

## 8. 文件结构

```
orchestrator/
├── __init__.py              # 导出 Orchestrator
├── orchestrator.py          # 主编排器实现
├── iteration_controller.py  # 迭代控制器
├── models.py                # 数据模型定义
└── utils.py                 # 工具函数
```

---

文档版本: 3.0
创建日期: 2026-02-06
更新日期: 2026-02-08
更新内容:
- 与 requirements.md 简化流程对齐
- 移除复杂的阶段 1-3（AST 分析、RVV 识别、独立函数生成）
- 简化为分析→优化→验证→迭代的流程
- 移除六阶段验证，使用 TSVC checksum 验证
- 简化数据模型和接口设计
