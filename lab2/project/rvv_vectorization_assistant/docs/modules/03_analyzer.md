# 模块设计文档 - analyzer（向量化分析）

## 1. 模块概述

### 1.1 职责
- 编译 C/C++ 代码获取向量化报告（`-fopt-info-vec`）
- 解析编译器输出，识别向量化成功/失败
- 分析向量化失败原因
- 统计向量指令使用情况

### 1.2 依赖
- config: 获取编译器配置
- 标准库: `subprocess`, `pathlib`, `re`, `tempfile`, `logging`

### 1.3 设计原则
- **简化优先**: 专注于向量化报告分析，不涉及 AST 处理
- **编译器报告驱动**: 使用 GCC `-fopt-info-vec` 获取向量化信息
- **远程执行支持**: 支持 SSH 远程编译（用于 RISC-V 目标）

## 2. 数据模型

### 2.1 编译器配置

```python
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class CompilerConfig:
    """编译器配置"""
    compiler: str = "gcc"
    architecture: str = "rv64gcv_zvfh"
    optimization_level: str = "O2"
    additional_flags: List[str] = field(default_factory=list)

    def get_compile_flags(self) -> List[str]:
        """获取完整编译标志"""
        flags = [
            f"-march={self.architecture}",
            f"-{self.optimization_level}",
            "-fopt-info-vec",  # 向量化报告
        ]
        flags.extend(self.additional_flags)
        return flags
```

### 2.2 分析结果

```python
from dataclasses import dataclass
from typing import Optional, List
from pathlib import Path

@dataclass
class VectorizationReport:
    """向量化分析报告"""
    function_name: str
    source_file: Path
    is_vectorized: bool
    vectorization_notes: List[str]  # 编译器向量化信息
    failure_reasons: List[str]      # 失败原因列表
    vector_instruction_count: int = 0
    compilation_output: str = ""

@dataclass
class AnalysisResult:
    """分析结果"""
    success: bool
    report: Optional[VectorizationReport] = None
    error_message: Optional[str] = None
```

## 3. 接口设计

### 3.1 VectorizationAnalyzer 类

```python
from pathlib import Path
from typing import Optional

class VectorizationAnalyzer:
    """向量化分析器"""

    def __init__(self, config_manager=None) -> None:
        """
        初始化分析器。

        Args:
            config_manager: 配置管理器
        """
        ...

    def analyze(
        self,
        source_file: Path,
        function_name: str,
        compiler_config: Optional[CompilerConfig] = None,
    ) -> AnalysisResult:
        """
        分析函数的向量化状态。

        流程：
        1. 使用 -fopt-info-vec 编译获取向量化报告
        2. 解析报告识别向量化成功/失败
        3. 提取失败原因
        4. 返回分析结果

        Args:
            source_file: 源文件路径
            function_name: 函数名
            compiler_config: 编译器配置（可选）

        Returns:
            分析结果
        """
        ...

    def parse_vectorization_report(
        self,
        compilation_output: str,
        function_name: str,
    ) -> VectorizationReport:
        """
        解析编译器向量化报告。

        Args:
            compilation_output: 编译器输出
            function_name: 函数名

        Returns:
            向量化报告
        """
        ...
```

### 3.2 CompilerManager 类

```python
from pathlib import Path
from typing import Optional, Tuple

class CompilerManager:
    """编译器管理器"""

    def __init__(self, config_manager=None) -> None:
        """初始化编译器管理器"""
        ...

    def compile_with_report(
        self,
        source_file: Path,
        compiler_config: Optional[CompilerConfig] = None,
    ) -> Tuple[bool, str, str]:
        """
        编译并获取向量化报告。

        Args:
            source_file: 源文件路径
            compiler_config: 编译器配置

        Returns:
            (成功标志, stdout, stderr)
        """
        ...

    def compile_to_assembly(
        self,
        source_file: Path,
        output_file: Optional[Path] = None,
        compiler_config: Optional[CompilerConfig] = None,
    ) -> Tuple[bool, Path]:
        """
        编译为汇编代码。

        Args:
            source_file: 源文件路径
            output_file: 输出文件路径（可选）
            compiler_config: 编译器配置

        Returns:
            (成功标志, 输出文件路径)
        """
        ...

    def is_compiler_available(self, compiler_name: str) -> bool:
        """检查编译器是否可用"""
        ...
```

## 4. 向量化报告解析

### 4.1 编译器输出格式

GCC `-fopt-info-vec` 输出示例：

```text
example.c:10:5: optimized: loop vectorized using 128 bit vectors
example.c:15:5: missed: couldn't vectorize loop
example.c:15:5: note: loop contains function calls or data references that cannot be analyzed
```

### 4.2 解析规则

| 标记 | 含义 | 处理方式 |
|-----|------|---------|
| `optimized:` | 向量化成功 | 标记为已向量化 |
| `missed:` | 向量化失败 | 提取失败原因 |
| `note:` | 补充说明 | 作为失败原因的详细信息 |

### 4.3 常见失败原因

| 失败原因 | 描述 |
|---------|------|
| `loop contains function calls` | 循环包含函数调用 |
| `data reference that cannot be analyzed` | 数据引用无法分析 |
| `not enough data-refs in basic block` | 基本块中数据引用不足 |
| `loop vectorization is not profitable` | 向量化不划算 |
| `existence of data dependence` | 存在数据依赖 |
| `unsupported data-type` | 不支持的数据类型 |

## 5. 远程执行支持

### 5.1 配置

```yaml
remote_execution:
  enabled: true
  ssh:
    host: "172.19.101.29"
    user: "root"
    port: 22
    key_file: "~/.ssh/id_rsa_milkv"
  remote_workspace: "/home/qtt/workspaces/rvv_vectorization_assistant"
  timeout: 300
```

### 5.2 远程编译流程

```
1. 上传源文件到远程服务器
2. 在远程执行编译命令
3. 获取编译输出（向量化报告）
4. （可选）下载生成的汇编文件
```

## 6. 使用示例

### 6.1 基本用法

```python
from pathlib import Path
from config import ConfigManager
from analyzer import VectorizationAnalyzer

# 初始化
config = ConfigManager()
analyzer = VectorizationAnalyzer(config)

# 分析函数
result = analyzer.analyze(
    source_file=Path("test_functions/basic_compute_functions.c"),
    function_name="VectorL2SquaredDistance",
)

if result.success:
    report = result.report
    if report.is_vectorized:
        print(f"函数已向量化，向量指令数: {report.vector_instruction_count}")
    else:
        print("向量化失败，原因:")
        for reason in report.failure_reasons:
            print(f"  - {reason}")
else:
    print(f"分析失败: {result.error_message}")
```

### 6.2 自定义编译器配置

```python
from analyzer import VectorizationAnalyzer, CompilerConfig

analyzer = VectorizationAnalyzer()

custom_config = CompilerConfig(
    compiler="gcc",
    architecture="rv64gcv_zvfh",
    optimization_level="O3",
    additional_flags=["-ffast-math"],
)

result = analyzer.analyze(
    source_file=Path("src/example.c"),
    function_name="add_arrays",
    compiler_config=custom_config,
)
```

## 7. 文件结构

```
analyzer/
├── __init__.py              # 导出 VectorizationAnalyzer, CompilerManager
├── vectorization_analyzer.py # VectorizationAnalyzer 实现
├── compiler_manager.py      # CompilerManager 实现
├── report_parser.py         # 向量化报告解析
└── models.py                # 数据模型定义
```

---

文档版本: 3.0
创建日期: 2026-02-06
更新日期: 2026-02-08
更新内容:
- 与 requirements.md 对齐
- 简化为向量化报告分析（移除复杂的 AST 处理）
- 专注于编译器 -fopt-info-vec 报告解析
- 简化数据模型（CompilerConfig, VectorizationReport, AnalysisResult）
- 添加常见失败原因列表
