# 模块设计文档 - input_parser（输入解析）

## 1. 模块概述

### 1.1 职责
- 解析测试套件配置文件（JSON 格式）
- 从内置函数库（60 个 pgvector 函数）中选择目标函数
- 加载函数配置和测试参数
- 支持自定义函数文件导入
- 提供输入验证和错误处理

### 1.2 依赖
- 内部依赖: `config`（ConfigManager）
- 标准库: `pathlib`, `json`, `logging`, `typing`

### 1.3 设计原则
- **简化优先**: 不进行 AST 提取，直接使用完整可执行的函数文件
- **内置函数库**: 优先从内置 60 个 pgvector 函数中选择
- **灵活输入**: 支持自定义函数文件导入

## 2. 数据模型

### 2.1 测试套件配置（JSON 格式）

```json
{
  "format_version": "1.0",
  "test_suite": "pgvector_test",
  "description": "pgvector函数向量化测试",
  "remote_execution": false,
  "source_file": "vector_functions/basic_compute_functions.c",
  "code_type": "c",
  "functions": [
    {
      "function_name": "VectorL2SquaredDistance",
      "description": "单精度向量L2平方距离计算",
      "user_variables": "",
      "code_type": "c"
    }
  ],
  "test_configuration": {
    "max_compilation_retries": 3,
    "retry_delay": 1.0,
    "timeout_per_stage": 300,
    "save_intermediate_results": true,
    "enable_detailed_logging": true
  }
}
```

### 2.2 字段说明

#### 顶层字段

| 字段 | 类型 | 必填 | 说明 |
|-----|------|------|------|
| `format_version` | string | 否 | 配置格式版本（默认 "1.0"） |
| `test_suite` | string | 否 | 测试套件名称 |
| `description` | string | 否 | 测试描述信息 |
| `remote_execution` | boolean | 否 | 是否远程执行（默认 false） |
| `source_file` | string | 是 | 源文件路径 |
| `code_type` | string | 是 | 代码类型（"c" 或 "c++"） |
| `functions` | array | 是 | 函数配置列表（至少 1 个） |
| `test_configuration` | object | 否 | 测试配置参数 |

#### functions 数组元素

| 字段 | 类型 | 必填 | 说明 |
|-----|------|------|------|
| `function_name` | string | 是 | 函数名 |
| `description` | string | 否 | 函数描述 |
| `user_variables` | string | 否 | 用户变量说明（可为空） |
| `code_type` | string | 否 | 代码类型（继承顶层） |

#### test_configuration 字段

| 字段 | 类型 | 默认值 | 说明 |
|-----|------|--------|------|
| `max_compilation_retries` | int | 3 | 最大编译重试次数 |
| `retry_delay` | float | 1.0 | 重试间隔（秒） |
| `timeout_per_stage` | int | 300 | 单阶段超时（秒） |
| `save_intermediate_results` | bool | true | 保存中间结果 |
| `enable_detailed_logging` | bool | true | 启用详细日志 |

### 2.3 函数配置模型

```python
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class FunctionConfig:
    """函数配置"""
    function_name: str
    source_file: Path
    code_type: str = "c"
    description: str = ""
    user_variables: str = ""


@dataclass
class TestSuiteConfig:
    """测试套件配置"""
    source_file: Path
    code_type: str
    functions: List[FunctionConfig]
    format_version: str = "1.0"
    test_suite: str = ""
    description: str = ""
    remote_execution: bool = False
    test_configuration: dict = field(default_factory=dict)
```

## 3. 接口设计

### 3.1 TestConfigParser 类

```python
from pathlib import Path
from typing import Dict, Any, Optional


class TestConfigParser:
    """测试配置解析器"""

    def __init__(self, config_manager=None) -> None:
        """
        初始化解析器。

        Args:
            config_manager: 配置管理器（可选）
        """
        ...

    def parse(self, config_file: Path) -> Dict[str, Any]:
        """
        解析测试配置文件。

        Args:
            config_file: 配置文件路径

        Returns:
            解析后的配置字典

        Raises:
            ParseError: JSON 解析失败
            ValidationError: 配置验证失败
            FileNotFoundError: 文件不存在
        """
        ...

    def validate(self, config: Dict[str, Any]) -> None:
        """
        验证配置完整性。

        验证项：
        - source_file 存在
        - code_type 为 "c" 或 "c++"
        - functions 非空
        - 每个函数包含 function_name

        Args:
            config: 配置字典

        Raises:
            ValidationError: 验证失败
        """
        ...


class FunctionLoader:
    """函数加载器"""

    def __init__(self, config_manager=None) -> None:
        """初始化加载器"""
        ...

    def load_function(self, source_file: Path, function_name: str) -> str:
        """
        从源文件中加载函数代码。

        Args:
            source_file: 源文件路径
            function_name: 函数名

        Returns:
            函数完整代码

        Raises:
            FunctionNotFoundError: 函数未找到
        """
        ...

    def list_builtin_functions(self) -> List[str]:
        """
        列出内置函数库中的函数。

        Returns:
            函数名列表（60 个 pgvector 函数）
        """
        ...

    def get_builtin_function_info(self, function_name: str) -> Optional[Dict[str, Any]]:
        """
        获取内置函数的元信息。

        Args:
            function_name: 函数名

        Returns:
            函数元信息字典，包含 description、category 等
        """
        ...
```

### 3.2 异常类

```python
class InputError(Exception):
    """输入相关错误基类"""
    pass


class ParseError(InputError):
    """解析错误"""
    pass


class ValidationError(InputError):
    """验证错误"""
    pass


class FunctionNotFoundError(InputError):
    """函数未找到错误"""
    pass
```

## 4. 内置函数库

### 4.1 函数分类

内置 60 个 pgvector 函数，分为 6 大类：

| 类别 | 函数数量 | 示例函数 |
|------|---------|---------|
| 向量距离计算 | 12 | `VectorL2SquaredDistance`, `VectorInnerProduct` |
| 向量算术运算 | 10 | `VectorAdd`, `VectorSub`, `VectorMul` |
| 向量归一化 | 6 | `VectorNorm`, `VectorNormalize` |
| IVF 相关 | 12 | `IVFCenterDistance`, `IVFQuantize` |
| 稀疏向量 | 10 | `SparseVectorDot`, `SparseVectorNorm` |
| 统计函数 | 10 | `VectorMean`, `VectorVariance` |

### 4.2 函数配置文件格式

内置函数配置保存在 `configs/builtin_functions.json`：

```json
{
  "functions": [
    {
      "name": "VectorL2SquaredDistance",
      "category": "distance",
      "description": "单精度向量L2平方距离计算",
      "source_file": "vector_functions/basic_compute_functions.c",
      "signature": "float VectorL2SquaredDistance(float *a, float *b, int dim)",
      "test_init": "init_VectorL2SquaredDistance",
      "test_checksum": "checksum_VectorL2SquaredDistance"
    }
  ]
}
```

## 5. 使用示例

### 5.1 解析测试配置

```python
from pathlib import Path
from input_parser import TestConfigParser

# 创建解析器
parser = TestConfigParser()

# 解析配置文件
config_file = Path("tests/pgvector_test_config.json")
config = parser.parse(config_file)

# 访问配置
print(f"源文件: {config['source_file']}")
print(f"函数数量: {len(config['functions'])}")
for func in config['functions']:
    print(f"  - {func['function_name']}")
```

### 5.2 加载内置函数

```python
from input_parser import FunctionLoader

loader = FunctionLoader()

# 列出所有内置函数
functions = loader.list_builtin_functions()
print(f"共有 {len(functions)} 个内置函数")

# 获取函数信息
info = loader.get_builtin_function_info("VectorL2SquaredDistance")
print(f"函数描述: {info['description']}")
print(f"函数类别: {info['category']}")
```

### 5.3 从源文件加载函数

```python
from pathlib import Path
from input_parser import FunctionLoader

loader = FunctionLoader()

# 加载函数代码
source_file = Path("vector_functions/basic_compute_functions.c")
code = loader.load_function(source_file, "VectorL2SquaredDistance")
print(f"代码长度: {len(code)} 字符")
```

## 6. 验证规则

### 6.1 配置文件验证

| 验证项 | 验证规则 | 错误消息 |
|-------|---------|---------|
| `source_file` | 必填，文件存在 | "source_file 不存在: {path}" |
| `code_type` | 必填，枚举（"c" 或 "c++"） | "code_type 必须是 'c' 或 'c++'" |
| `functions` | 必填，数组，至少 1 个元素 | "functions 数组为空" |
| `function_name` | 必填，字符串，非空 | "function_name 不能为空" |

### 6.2 函数加载验证

| 验证项 | 验证规则 | 错误消息 |
|-------|---------|---------|
| 源文件 | 文件存在、可读 | "源文件不存在或不可读" |
| 函数名 | 在源文件中找到函数定义 | "在文件中未找到函数 {name}" |

## 7. 文件结构

```
input_parser/
├── __init__.py           # 导出 TestConfigParser, FunctionLoader
├── config_parser.py      # TestConfigParser 实现
├── function_loader.py    # FunctionLoader 实现
├── exceptions.py         # 异常类定义
└── builtin_registry.py   # 内置函数注册表
```

---

文档版本: 3.0
创建日期: 2026-02-06
更新日期: 2026-02-08
更新内容:
- 与 requirements.md 简化流程对齐
- 移除 AST 提取复杂逻辑（ASTExtractor/ASTProcessor）
- 添加内置函数库支持（60 个 pgvector 函数）
- 简化数据模型和接口设计
