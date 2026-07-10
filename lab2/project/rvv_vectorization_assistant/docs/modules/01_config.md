# 模块设计文档 - config（配置管理）

## 1. 模块概述

### 1.1 职责
- 管理项目所有配置项（YAML 加载、解析、访问）
- 支持环境变量替换（格式：`${VAR_NAME}` 或 `${VAR_NAME:default}`）
- 提供分层配置访问接口（`get_config` / `has_config`）
- 提供配置校验与刷新接口（`validate_config` / `refresh_config`）

### 1.2 依赖
- 外部依赖: `pyyaml`
- 标准库: `os`, `re`, `copy`, `pathlib`

### 1.3 设计原则
- **简化优先**: 配置项围绕 TSVC 风格验证流程设计
- **字典存储**: 配置数据使用 `dict`，避免过度建模
- **显式失败**: 缺失配置时通过提示 + 返回 `None` 暴露问题

## 2. 配置文件格式

### 2.1 config.yaml 顶层结构

```yaml
# rvv_vectorization_assistant 配置文件

# 编译器配置
compiler:
  gcc_path: "gcc"
  flags:
    - "-march=rv64gcv_zvfh"
    - "-O2"
    - "-lm"

# LLM 配置
llm:
  base_url: "https://api.siliconflow.cn/v1"
  api_key: "${LLM_API_KEY}"
  model: "Qwen/Qwen2.5-Coder-7B-Instruct"
  timeout: 300
  max_tokens: 8000
  temperature: 0.1

# 测试函数库配置
test_functions:
  source_dir: "vector_functions"
  default_iterations: 10000
  warmup_iterations: 100
  test_dimensions: [128, 512, 2048]

# TSVC 风格验证配置
validation:
  # checksum 比较容差
  float_tolerance: 1e-5
  double_tolerance: 1e-10
  # 性能测试
  benchmark_runs: 5
  warmup_runs: 2
  # 目标加速比
  target_speedup: 1.2

# 优化配置
optimization:
  max_iterations: 3
  enable_rvv_intrinsics: true
  knowledge_base_path: "knowledge/rvv_intrinsics"

# 远程执行配置（可选）
remote_execution:
  enabled: false
  ssh:
    host: "172.19.101.29"
    user: "root"
    port: 22
    key_file: "~/.ssh/id_rsa_milkv"
  remote_workspace: "/home/qtt/workspaces/rvv_vectorization_assistant"
  timeout: 300

# 输出目录
paths:
  output_dir: "./output"
  log_dir: "${paths.output_dir}/logs"
  temp_dir: "${paths.output_dir}/temp"
  results_dir: "${paths.output_dir}/results"
```

### 2.2 必填字段

| 字段路径 | 类型 | 说明 | 示例 |
|---------|------|------|------|
| compiler.gcc_path | str | GCC 编译器路径 | `"gcc"` |
| compiler.flags | list[str] | 编译参数列表 | `["-march=rv64gcv_zvfh", "-O2"]` |
| llm.api_key | str | LLM API 密钥 | `"${LLM_API_KEY}"` |
| llm.model | str | LLM 模型名称 | `"Qwen/Qwen2.5-Coder-7B-Instruct"` |

### 2.3 TSVC 验证相关配置

| 字段路径 | 类型 | 默认值 | 说明 |
|---------|------|--------|------|
| validation.float_tolerance | float | 1e-5 | 单精度浮点比较容差 |
| validation.double_tolerance | float | 1e-10 | 双精度浮点比较容差 |
| validation.benchmark_runs | int | 5 | 性能测试运行次数 |
| validation.warmup_runs | int | 2 | 预热运行次数 |
| validation.target_speedup | float | 1.2 | 目标加速比阈值 |

### 2.4 测试函数库配置

| 字段路径 | 类型 | 默认值 | 说明 |
|---------|------|--------|------|
| test_functions.source_dir | str | "vector_functions" | 测试函数源码目录 |
| test_functions.default_iterations | int | 10000 | 默认测试迭代次数 |
| test_functions.warmup_iterations | int | 100 | 预热迭代次数 |
| test_functions.test_dimensions | list[int] | [128, 512, 2048] | 测试向量维度 |

### 2.5 优化配置

| 字段路径 | 类型 | 默认值 | 说明 |
|---------|------|--------|------|
| optimization.max_iterations | int | 3 | 最大优化迭代次数 |
| optimization.enable_rvv_intrinsics | bool | true | 是否启用 RVV intrinsics |
| optimization.knowledge_base_path | str | "knowledge/rvv_intrinsics" | 知识库路径 |

## 3. 接口设计

### 3.1 ConfigManager 类

```python
from pathlib import Path
from typing import Any, Dict, Optional


class ConfigManager:
    """配置管理器"""

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        """
        初始化配置管理器。

        Args:
            config_path: 配置文件路径
        """
        ...

    def get_config(self, path: Optional[str] = None) -> Any:
        """
        获取配置项。

        Args:
            path: 配置路径（如 "llm.model"），None 返回完整配置

        Returns:
            配置值，缺失时返回 None
        """
        ...

    def has_config(self, path: str) -> bool:
        """检查配置路径是否存在"""
        ...

    def validate_config(self) -> bool:
        """
        校验配置完整性。

        校验项：
        - compiler.gcc_path 存在
        - compiler.flags 非空列表
        - llm.api_key 非空
        - llm.model 非空

        Returns:
            校验是否通过
        """
        ...

    def refresh_config(self) -> None:
        """重新加载配置文件"""
        ...

    def get_config_path(self) -> str:
        """返回配置文件路径"""
        ...

    def is_config_loaded(self) -> bool:
        """配置是否成功加载"""
        ...


# 便捷访问方法
def get_compiler_config(self) -> Dict[str, Any]:
    """获取编译器配置"""
    return self.get_config("compiler") or {}

def get_llm_config(self) -> Dict[str, Any]:
    """获取 LLM 配置"""
    return self.get_config("llm") or {}

def get_validation_config(self) -> Dict[str, Any]:
    """获取验证配置（TSVC 风格）"""
    return self.get_config("validation") or {}

def get_test_functions_config(self) -> Dict[str, Any]:
    """获取测试函数库配置"""
    return self.get_config("test_functions") or {}

def get_optimization_config(self) -> Dict[str, Any]:
    """获取优化配置"""
    return self.get_config("optimization") or {}

def get_remote_execution_config(self) -> Dict[str, Any]:
    """获取远程执行配置"""
    return self.get_config("remote_execution") or {}
```

## 4. 变量解析规范

### 4.1 环境变量替换

**语法**：
- `${VAR_NAME}`：存在则替换；不存在则替换为 `__MISSING_ENV_VAR_<VAR_NAME>__`
- `${VAR_NAME:default}`：存在则替换；不存在则使用 `default`

**示例**：
```yaml
llm:
  api_key: "${LLM_API_KEY}"  # 必须设置环境变量
  timeout: "${LLM_TIMEOUT:300}"  # 有默认值
```

### 4.2 配置内部引用

**语法**：`${section.key}` - 引用同一配置文件中的其他配置项

**示例**：
```yaml
paths:
  output_dir: "./output"
  log_dir: "${paths.output_dir}/logs"   # 解析为 "./output/logs"
  temp_dir: "${paths.output_dir}/temp"  # 解析为 "./output/temp"
```

## 5. 使用示例

### 5.1 基本用法

```python
from config import ConfigManager

# 初始化
config = ConfigManager("config/config.yaml")

# 校验配置
if not config.validate_config():
    raise RuntimeError("配置校验失败")

# 获取配置
gcc_path = config.get_config("compiler.gcc_path")
tolerance = config.get_config("validation.float_tolerance")

# 便捷方法
llm_cfg = config.get_llm_config()
validation_cfg = config.get_validation_config()
```

### 5.2 获取 TSVC 验证配置

```python
from config import ConfigManager

config = ConfigManager()
validation = config.get_validation_config()

# TSVC 风格验证参数
float_tol = validation.get("float_tolerance", 1e-5)
benchmark_runs = validation.get("benchmark_runs", 5)
warmup_runs = validation.get("warmup_runs", 2)
target_speedup = validation.get("target_speedup", 1.2)
```

### 5.3 获取测试函数库配置

```python
from config import ConfigManager

config = ConfigManager()
test_func_cfg = config.get_test_functions_config()

# 测试参数
iterations = test_func_cfg.get("default_iterations", 10000)
warmup = test_func_cfg.get("warmup_iterations", 100)
dimensions = test_func_cfg.get("test_dimensions", [128, 512, 2048])
```

## 6. 文件结构

```
config/
├── __init__.py           # 导出 ConfigManager
├── settings.py           # ConfigManager 实现
└── config.yaml           # 项目配置文件
```

## 7. 环境变量设置

### Windows PowerShell
```powershell
$env:LLM_API_KEY = "sk-your-api-key"
```

### Linux/Mac Bash
```bash
export LLM_API_KEY="sk-your-api-key"
```

---

文档版本: 3.0
创建日期: 2026-02-06
更新日期: 2026-02-08
更新内容:
- 与 requirements.md 简化流程对齐
- 添加 TSVC 风格验证配置
- 添加测试函数库配置
- 简化配置结构，移除复杂的六阶段验证配置
