# 模块设计文档 - validator（验证器）

## 1. 模块概述

### 1.1 职责
- 编译优化后的函数代码
- 执行 TSVC 风格的 checksum 语义验证
- 执行性能测试（预热 + 多次运行 + 计算加速比）
- 生成验证报告

### 1.2 依赖
- config: 获取验证配置（ValidationConfig）
- 标准库: `subprocess`, `pathlib`, `json`, `time`, `logging`

### 1.3 设计原则
- **TSVC 风格验证**: 使用 checksum 比较进行语义验证
- **简化流程**: 不使用六阶段验证，直接编译→运行→比对
- **远程执行**: 支持 SSH 远程编译和执行

## 2. TSVC 风格验证框架

### 2.1 验证流程

```
1. 编译原始函数 → 运行 → 计算 checksum_original
2. 编译优化函数 → 运行 → 计算 checksum_optimized
3. 比较 checksum（容差内相等 = 语义一致）
4. 性能测试（预热 + 多次运行）
5. 计算加速比
```

### 2.2 checksum 计算方法

TSVC 风格的 checksum 通过累加数组元素实现：

```c
// 单精度 checksum
float checksum_float(float *arr, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += arr[i];
    }
    return sum;
}

// 双精度 checksum
double checksum_double(double *arr, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += arr[i];
    }
    return sum;
}
```

### 2.3 容差比较规则

| 数据类型 | 容差 | 比较方法 |
|---------|------|---------|
| float | 1e-5 | `|a - b| / max(|a|, |b|, 1e-10) < tolerance` |
| double | 1e-10 | `|a - b| / max(|a|, |b|, 1e-20) < tolerance` |

## 3. 数据模型

### 3.1 验证配置

```python
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ValidationConfig:
    """TSVC 风格验证配置"""

    # checksum 比较容差
    float_tolerance: float = 1e-5
    double_tolerance: float = 1e-10

    # 性能测试参数
    benchmark_runs: int = 5
    warmup_runs: int = 2

    # 目标加速比
    target_speedup: float = 1.2

    # 编译参数
    compiler: str = "gcc"
    compiler_flags: List[str] = field(default_factory=lambda: [
        "-march=rv64gcv_zvfh", "-O2", "-lm"
    ])

    # 超时设置
    compilation_timeout: int = 60
    execution_timeout: int = 300

    # 远程执行
    remote_execution: bool = False
```

### 3.2 验证结果

```python
from dataclasses import dataclass
from typing import Optional
from enum import Enum


class ValidationStatus(Enum):
    """验证状态"""
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"


@dataclass
class ChecksumResult:
    """checksum 比较结果"""
    original_checksum: float
    optimized_checksum: float
    tolerance: float
    match: bool
    relative_error: float


@dataclass
class PerformanceResult:
    """性能测试结果"""
    original_time_ns: int
    optimized_time_ns: int
    speedup: float
    meets_target: bool


@dataclass
class ValidationResult:
    """验证结果"""
    function_name: str
    status: ValidationStatus

    # 语义验证
    checksum_result: Optional[ChecksumResult] = None
    semantic_passed: bool = False

    # 性能验证
    performance_result: Optional[PerformanceResult] = None
    performance_passed: bool = False

    # 错误信息
    error_message: Optional[str] = None
    compilation_error: Optional[str] = None
    runtime_error: Optional[str] = None
```

## 4. 接口设计

### 4.1 ChecksumValidator 类

```python
from pathlib import Path
from typing import Dict, Any, Optional


class ChecksumValidator:
    """TSVC 风格 checksum 验证器"""

    def __init__(self, config: ValidationConfig) -> None:
        """
        初始化验证器。

        Args:
            config: 验证配置
        """
        ...

    def validate_semantic(
        self,
        original_code: str,
        optimized_code: str,
        function_name: str,
        test_data: Dict[str, Any],
    ) -> ChecksumResult:
        """
        执行语义验证（checksum 比较）。

        Args:
            original_code: 原始函数代码
            optimized_code: 优化后函数代码
            function_name: 函数名
            test_data: 测试数据（由 init 函数生成）

        Returns:
            checksum 比较结果
        """
        ...

    def compare_checksum(
        self,
        original: float,
        optimized: float,
        tolerance: float,
    ) -> bool:
        """
        比较两个 checksum 值。

        Args:
            original: 原始 checksum
            optimized: 优化后 checksum
            tolerance: 容差

        Returns:
            是否在容差范围内相等
        """
        ...
```

### 4.2 PerformanceTester 类

```python
from typing import List


class PerformanceTester:
    """性能测试器"""

    def __init__(self, config: ValidationConfig) -> None:
        """初始化测试器"""
        ...

    def run_performance_test(
        self,
        original_code: str,
        optimized_code: str,
        function_name: str,
        test_data: Dict[str, Any],
    ) -> PerformanceResult:
        """
        执行性能测试。

        流程：
        1. 预热运行（warmup_runs 次）
        2. 正式运行（benchmark_runs 次）
        3. 取中位数作为最终时间
        4. 计算加速比

        Args:
            original_code: 原始函数代码
            optimized_code: 优化后函数代码
            function_name: 函数名
            test_data: 测试数据

        Returns:
            性能测试结果
        """
        ...

    def calculate_speedup(
        self,
        original_time_ns: int,
        optimized_time_ns: int,
    ) -> float:
        """计算加速比"""
        ...
```

### 4.3 ValidationManager 类

```python
class ValidationManager:
    """验证管理器（门面类）"""

    def __init__(self, config_manager=None) -> None:
        """初始化验证管理器"""
        ...

    def validate(
        self,
        original_code: str,
        optimized_code: str,
        function_name: str,
        test_init_func: str,
        test_checksum_func: str,
    ) -> ValidationResult:
        """
        执行完整验证流程。

        流程：
        1. 调用 init 函数生成测试数据
        2. 执行语义验证（checksum 比较）
        3. 执行性能测试
        4. 生成验证结果

        Args:
            original_code: 原始函数代码
            optimized_code: 优化后函数代码
            function_name: 函数名
            test_init_func: 测试初始化函数名
            test_checksum_func: checksum 计算函数名

        Returns:
            验证结果
        """
        ...
```

## 5. TSVC 测试函数规范

### 5.1 测试函数命名约定

每个测试函数需要配套的 init 和 checksum 函数：

| 主函数 | init 函数 | checksum 函数 |
|-------|-----------|---------------|
| `VectorL2SquaredDistance` | `init_VectorL2SquaredDistance` | `checksum_VectorL2SquaredDistance` |
| `VectorAdd` | `init_VectorAdd` | `checksum_VectorAdd` |

### 5.2 init 函数规范

```c
/**
 * 初始化测试数据
 *
 * @param dim 向量维度
 * @return 初始化的测试数据结构
 */
void init_VectorL2SquaredDistance(int dim) {
    // 分配内存
    a = (float*)malloc(dim * sizeof(float));
    b = (float*)malloc(dim * sizeof(float));

    // 使用固定种子初始化
    srand(12345);
    for (int i = 0; i < dim; i++) {
        a[i] = (float)rand() / RAND_MAX;
        b[i] = (float)rand() / RAND_MAX;
    }
}
```

### 5.3 checksum 函数规范

```c
/**
 * 计算结果的 checksum
 *
 * @return checksum 值
 */
float checksum_VectorL2SquaredDistance() {
    // 调用被测函数
    float result = VectorL2SquaredDistance(a, b, dim);

    // 返回结果作为 checksum
    return result;
}
```

## 6. 测试程序模板

### 6.1 语义测试程序

```c
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// 被测函数声明
{function_declaration}

// 测试数据
{test_data_declarations}

// init 函数
{init_function}

// checksum 函数
{checksum_function}

int main() {
    // 初始化测试数据
    init_{function_name}({test_dimensions});

    // 计算 checksum
    float checksum = checksum_{function_name}();

    // 输出 checksum
    printf("CHECKSUM:%.10e\n", checksum);

    return 0;
}
```

### 6.2 性能测试程序

```c
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// 被测函数声明
{function_declaration}

// 测试数据
{test_data_declarations}

// init 函数
{init_function}

static inline long long monotonic_time_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + (long long)ts.tv_nsec;
}

int main() {
    const int iterations = {default_iterations};
    const int warmup = {warmup_iterations};

    // 初始化测试数据
    init_{function_name}({test_dimensions});

    // 预热
    for (int i = 0; i < warmup; i++) {
        {function_call};
    }

    // 正式测试
    long long start = monotonic_time_ns();
    for (int i = 0; i < iterations; i++) {
        {function_call};
    }
    long long end = monotonic_time_ns();

    printf("FUNC_TOTAL_TIME_NS:%lld\n", (end - start));

    return 0;
}
```

## 7. 输出格式

### 7.1 语义测试输出

```text
CHECKSUM:1.2345678901e+02
```

### 7.2 性能测试输出

```text
FUNC_TOTAL_TIME_NS:123456789
```

### 7.3 验证报告格式

```json
{
  "function_name": "VectorL2SquaredDistance",
  "status": "passed",
  "semantic": {
    "original_checksum": 1.2345678901e+02,
    "optimized_checksum": 1.2345678900e+02,
    "tolerance": 1e-5,
    "match": true,
    "relative_error": 8.1e-11
  },
  "performance": {
    "original_time_ns": 1000000,
    "optimized_time_ns": 500000,
    "speedup": 2.0,
    "meets_target": true
  }
}
```

## 8. 使用示例

### 8.1 基本用法

```python
from validator import ValidationManager
from config import ConfigManager

# 初始化
config = ConfigManager()
validator = ValidationManager(config)

# 执行验证
result = validator.validate(
    original_code=original_function_code,
    optimized_code=optimized_function_code,
    function_name="VectorL2SquaredDistance",
    test_init_func="init_VectorL2SquaredDistance",
    test_checksum_func="checksum_VectorL2SquaredDistance",
)

# 检查结果
if result.status == ValidationStatus.PASSED:
    print(f"验证通过，加速比: {result.performance_result.speedup:.2f}x")
else:
    print(f"验证失败: {result.error_message}")
```

### 8.2 仅语义验证

```python
from validator import ChecksumValidator, ValidationConfig

config = ValidationConfig(float_tolerance=1e-5)
validator = ChecksumValidator(config)

result = validator.validate_semantic(
    original_code=original_code,
    optimized_code=optimized_code,
    function_name="VectorAdd",
    test_data={"dim": 1024},
)

if result.match:
    print("语义一致")
else:
    print(f"语义不一致，相对误差: {result.relative_error}")
```

## 9. 文件结构

```
validator/
├── __init__.py              # 导出 ValidationManager, ChecksumValidator
├── checksum_validator.py    # ChecksumValidator 实现
├── performance_tester.py    # PerformanceTester 实现
├── validation_manager.py    # ValidationManager 实现
├── models.py                # 数据模型定义
└── test_templates.py        # 测试程序模板
```

---

文档版本: 3.0
创建日期: 2026-02-06
更新日期: 2026-02-08
更新内容:
- 与 requirements.md 简化流程对齐
- 替换六阶段验证为 TSVC 风格 checksum 验证
- 简化数据模型（移除 ConditionalBlock、DualCompilationResult 等）
- 添加 TSVC 测试函数规范（init/checksum 函数）
- 简化接口设计（ChecksumValidator、PerformanceTester）
