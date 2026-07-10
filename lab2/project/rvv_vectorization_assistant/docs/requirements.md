# RVV Vectorization Assistant - 项目需求文档

## 1. 项目概述

### 1.1 项目背景
本项目是从 `rvv_intrinsics_optimizer` 项目衍生的独立工具，专注于**简化的向量化优化流程**。原项目包含完整的5阶段流水线（AST分析→RVV识别→独立函数生成→向量化分析→知识库查询），而本项目针对**已有完整可执行测试函数**的场景进行优化。

### 1.2 项目目标
- 提供简化的向量化分析和优化流程
- 接受完整的可编译执行的测试函数文件作为输入
- 使用 TSVC 风格的测试框架进行语义一致性验证和性能测试
- 保留迭代优化逻辑，支持多轮优化尝试

### 1.3 与原项目的区别

| 特性 | rvv_intrinsics_optimizer | rvv_vectorization_assistant |
|------|--------------------------|----------------------------|
| 输入 | 源代码文件 + 函数名 | 完整可执行测试函数文件 + I/O数据 |
| RVV识别阶段 | ✓ 执行 | ✗ 跳过 |
| 独立函数生成 | ✓ 执行 | ✗ 跳过 |
| AST分析 | ✓ 执行 | ✓ 执行（用于代码理解） |
| 向量化分析 | ✓ 执行 | ✓ 执行 |
| 知识库查询 | ✓ 执行 | ✓ 执行 |
| 验证方式 | 生成测试函数 | TSVC风格测试框架 |
| 迭代优化 | ✓ 支持 | ✓ 支持 |

## 2. 测试函数库（test_functions 模块）

### 2.1 模块概述

本项目内置60个来自 pgvector 的向量计算函数，已封装在 `test_functions/` 目录中。采用 **TSVC 风格的测试框架**进行语义验证和性能测试。

### 2.2 函数清单

#### 2.2.1 单精度向量距离计算（4个）
| 函数名 | 描述 | 参数 |
|--------|------|------|
| VectorL2SquaredDistance | L2平方距离 | (int dim, float *ax, float *bx) -> float |
| VectorInnerProduct | 内积 | (int dim, float *ax, float *bx) -> float |
| VectorCosineSimilarity | 余弦相似度 | (int dim, float *ax, float *bx) -> double |
| VectorL1Distance | L1距离 | (int dim, float *ax, float *bx) -> float |

#### 2.2.2 半精度向量距离计算（4个）
| 函数名 | 描述 | 参数 |
|--------|------|------|
| HalfvecL2SquaredDistanceDefault | L2平方距离 | (int dim, half *ax, half *bx) -> float |
| HalfvecInnerProductDefault | 内积 | (int dim, half *ax, half *bx) -> float |
| HalfvecCosineSimilarityDefault | 余弦相似度 | (int dim, half *ax, half *bx) -> double |
| HalfvecL1DistanceDefault | L1距离 | (int dim, half *ax, half *bx) -> float |

#### 2.2.3 位向量计算（2个）
| 函数名 | 描述 | 参数 |
|--------|------|------|
| BitHammingDistanceDefault | 汉明距离 | (uint32 bytes, uchar *ax, uchar *bx, uint64 dist) -> uint64 |
| BitJaccardDistanceDefault | Jaccard距离 | (uint32 bytes, uchar *ax, uchar *bx, ab, aa, bb) -> double |

#### 2.2.4 向量算术运算（10个）
| 函数名 | 描述 | 参数 |
|--------|------|------|
| VectorAdd | 向量加法 | (int dim, float *ax, float *bx, float *rx) |
| VectorSub | 向量减法 | (int dim, float *ax, float *bx, float *rx) |
| VectorMul | 向量乘法 | (int dim, float *ax, float *bx, float *rx) |
| VectorNorm | L2范数 | (int dim, float *ax) -> double |
| VectorL2Normalize | L2归一化 | (int dim, float *ax, float *rx) |
| HalfvecAdd | 半精度加法 | (int dim, half *ax, half *bx, half *rx) |
| HalfvecSub | 半精度减法 | (int dim, half *ax, half *bx, half *rx) |
| HalfvecMul | 半精度乘法 | (int dim, half *ax, half *bx, half *rx) |
| HalfvecNorm | 半精度L2范数 | (int dim, half *ax) -> double |
| HalfvecL2Normalize | 半精度L2归一化 | (int dim, half *ax, half *rx) |

#### 2.2.5 IVF相关函数（5个）
| 函数名 | 描述 | 参数 |
|--------|------|------|
| VectorUpdateCenter | 中心更新 | (int dim, float *x, float *center) |
| VectorSumCenter | 中心求和 | (int dim, float *vec, float *sum) |
| HalfvecUpdateCenter | 半精度中心更新 | (int dim, float *x, half *center) |
| HalfvecSumCenter | 半精度中心求和 | (int dim, half *vec, float *sum) |
| BitSumCenter | 位向量中心求和 | (int dims, uchar *bits, float *sum) |

#### 2.2.6 稀疏向量函数（7个）
| 函数名 | 描述 |
|--------|------|
| SparsevecL2SquaredDistance | 稀疏向量L2平方距离 |
| SparsevecInnerProduct | 稀疏向量内积 |
| SparsevecL1Distance | 稀疏向量L1距离 |
| SparsevecCosineSimilarity | 稀疏向量余弦相似度 |
| SparsevecNorm | 稀疏向量L2范数 |
| SparsevecL2NormalizeCore | 稀疏向量L2归一化 |
| VectorToSparseCore | 密集转稀疏 |

#### 2.2.7 向量连接与量化（6个）
| 函数名 | 描述 |
|--------|------|
| VectorConcatCore | 向量连接 |
| HalfvecConcatCore | 半精度向量连接 |
| VectorBinaryQuantizeCore | 向量二进制量化 |
| HalfvecBinaryQuantizeCore | 半精度二进制量化 |
| VectorSubvectorCore | 子向量提取 |
| HalfvecSubvectorCore | 半精度子向量提取 |

#### 2.2.8 统计函数（20个）
| 函数名 | 描述 |
|--------|------|
| VectorSum | 元素求和 |
| VectorMean | 平均值 |
| VectorMax | 最大值 |
| VectorMin | 最小值 |
| VectorL1Norm | L1范数 |
| VectorSquaredSum | 平方和 |
| VectorStdDev | 标准差 |
| VectorVariance | 方差 |
| VectorChebyshevDistance | 切比雪夫距离 |
| VectorMinkowskiDistance | 闵可夫斯基距离 |
| HalfvecSum | 半精度元素求和 |
| HalfvecMean | 半精度平均值 |
| HalfvecMax | 半精度最大值 |
| HalfvecMin | 半精度最小值 |
| HalfvecL1Norm | 半精度L1范数 |
| HalfvecSquaredSum | 半精度平方和 |
| HalfvecStdDev | 半精度标准差 |
| HalfvecVariance | 半精度方差 |
| HalfvecChebyshevDistance | 半精度切比雪夫距离 |
| HalfvecMinkowskiDistance | 半精度闵可夫斯基距离 |

### 2.3 测试框架设计（TSVC风格）

采用 TSVC_2 的测试方法，为每个函数提供：
1. **数据初始化函数** - `initialise_<function_name>()`
2. **校验和计算函数** - `calc_checksum_<function_name>()`
3. **测试执行函数** - `test_<function_name>()`

#### 2.3.1 测试框架结构

```
test_functions/
├── basic_compute_functions.c    # 60个函数实现
├── basic_compute_functions.h    # 函数声明和类型定义
├── test_harness/
│   ├── test_common.h            # 测试公共头文件
│   ├── test_common.c            # 测试公共函数
│   ├── array_defs.h             # 数组定义
│   ├── test_vector_funcs.c      # 单精度向量函数测试
│   ├── test_halfvec_funcs.c     # 半精度向量函数测试
│   ├── test_bit_funcs.c         # 位向量函数测试
│   ├── test_sparse_funcs.c      # 稀疏向量函数测试
│   └── test_stat_funcs.c        # 统计函数测试
├── benchmark/
│   └── benchmark_harness.c      # 基准测试工具
└── configs/
    └── function_configs.json    # 函数配置文件
```

#### 2.3.2 测试公共头文件（test_common.h）

```c
#ifndef TEST_COMMON_H
#define TEST_COMMON_H

#include <sys/time.h>
#include <stdint.h>

/* 测试配置 */
#define TEST_ITERATIONS 10000
#define TEST_DIM_SMALL 128
#define TEST_DIM_MEDIUM 512
#define TEST_DIM_LARGE 2048
#define ARRAY_ALIGNMENT 64

/* 浮点比较容差 */
#define FLOAT_TOLERANCE 1e-5
#define DOUBLE_TOLERANCE 1e-10

/* 测试参数结构体 */
struct test_args_t {
    struct timeval t1;
    struct timeval t2;
    void *arg_info;
};

/* 测试结果结构体 */
typedef struct {
    double checksum;           /* 校验和 */
    double elapsed_time_sec;   /* 执行时间 */
    int passed;                /* 是否通过 */
    char error_msg[256];       /* 错误信息 */
} test_result_t;

/* 初始化和校验函数类型 */
typedef void (*init_func_t)(const char *name);
typedef double (*checksum_func_t)(const char *name);
typedef test_result_t (*test_func_t)(struct test_args_t *);

/* 公共函数声明 */
void init_test_arrays(const char *func_name);
double calc_test_checksum(const char *func_name);
int compare_checksum(double expected, double actual, double tolerance);
void time_test_function(test_func_t func, void *arg_info, test_result_t *result);

#endif
```

#### 2.3.3 单精度向量函数测试示例

```c
/* test_vector_funcs.c */
#include "test_common.h"
#include "basic_compute_functions.h"

/* 全局测试数组 */
static __attribute__((aligned(ARRAY_ALIGNMENT))) float ax[TEST_DIM_LARGE];
static __attribute__((aligned(ARRAY_ALIGNMENT))) float bx[TEST_DIM_LARGE];
static __attribute__((aligned(ARRAY_ALIGNMENT))) float rx[TEST_DIM_LARGE];

/* ========== VectorL2SquaredDistance 测试 ========== */

void init_VectorL2SquaredDistance(void) {
    /* 初始化测试数据 */
    for (int i = 0; i < TEST_DIM_LARGE; i++) {
        ax[i] = 1.0f / (i + 1);
        bx[i] = 1.0f / ((i + 1) * (i + 1));
    }
}

double checksum_VectorL2SquaredDistance(int dim) {
    return (double) VectorL2SquaredDistance(dim, ax, bx);
}

test_result_t test_VectorL2SquaredDistance(struct test_args_t *args) {
    test_result_t result = {0};
    int dim = *(int *)args->arg_info;

    init_VectorL2SquaredDistance();

    /* 计算参考结果（使用原始实现） */
    float expected = 0.0f;
    for (int i = 0; i < dim; i++) {
        float diff = ax[i] - bx[i];
        expected += diff * diff;
    }

    gettimeofday(&args->t1, NULL);

    for (int iter = 0; iter < TEST_ITERATIONS; iter++) {
        result.checksum = VectorL2SquaredDistance(dim, ax, bx);
    }

    gettimeofday(&args->t2, NULL);

    /* 验证结果 */
    result.passed = compare_checksum(expected, result.checksum, FLOAT_TOLERANCE);
    if (!result.passed) {
        snprintf(result.error_msg, sizeof(result.error_msg),
                 "Expected: %f, Got: %f", expected, result.checksum);
    }

    /* 计算执行时间 */
    result.elapsed_time_sec =
        (args->t2.tv_sec - args->t1.tv_sec) +
        (args->t2.tv_usec - args->t1.tv_usec) / 1000000.0;

    return result;
}

/* ========== VectorInnerProduct 测试 ========== */
/* ... 类似结构 ... */

/* ========== VectorAdd 测试 ========== */

void init_VectorAdd(void) {
    for (int i = 0; i < TEST_DIM_LARGE; i++) {
        ax[i] = (float) i;
        bx[i] = (float) (i * 2);
        rx[i] = 0.0f;
    }
}

double checksum_VectorAdd(int dim) {
    /* 计算结果数组的校验和 */
    double sum = 0.0;
    for (int i = 0; i < dim; i++) {
        sum += rx[i];
    }
    return sum;
}

test_result_t test_VectorAdd(struct test_args_t *args) {
    test_result_t result = {0};
    int dim = *(int *)args->arg_info;

    init_VectorAdd();

    /* 计算参考结果 */
    float expected_sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        expected_sum += ax[i] + bx[i];
    }

    gettimeofday(&args->t1, NULL);

    for (int iter = 0; iter < TEST_ITERATIONS; iter++) {
        VectorAdd(dim, ax, bx, rx);
    }

    gettimeofday(&args->t2, NULL);

    result.checksum = checksum_VectorAdd(dim);
    result.passed = compare_checksum(expected_sum, result.checksum, FLOAT_TOLERANCE);

    result.elapsed_time_sec =
        (args->t2.tv_sec - args->t1.tv_sec) +
        (args->t2.tv_usec - args->t1.tv_usec) / 1000000.0;

    return result;
}
```

#### 2.3.4 函数配置文件（function_configs.json）

```json
{
    "functions": [
        {
            "name": "VectorL2SquaredDistance",
            "category": "vector_distance",
            "return_type": "float",
            "params": ["int dim", "float *ax", "float *bx"],
            "test_config": {
                "test_dimensions": [128, 512, 2048],
                "iterations": 10000,
                "warmup_iterations": 100,
                "tolerance": 1e-5
            }
        },
        {
            "name": "VectorAdd",
            "category": "vector_arithmetic",
            "return_type": "void",
            "params": ["int dim", "float *ax", "float *bx", "float *rx"],
            "test_config": {
                "test_dimensions": [128, 512, 2048],
                "iterations": 10000,
                "warmup_iterations": 100,
                "tolerance": 1e-5
            },
            "checksum_method": "sum_output_array"
        }
    ]
}
```

## 3. 功能需求

### 3.1 核心功能

#### F1: 测试函数管理
- **输入**: 函数名或函数配置文件
- **功能**:
  - 从内置函数库选择目标函数
  - 加载函数配置和测试参数
  - 支持自定义函数导入
- **输出**: 函数对象和配置信息

#### F2: 测试执行框架
- **输入**: 目标函数 + 测试配置
- **功能**:
  - 初始化测试数据（TSVC风格）
  - 执行语义一致性测试（checksum验证）
  - 执行性能测试（多次运行取平均）
- **输出**: 测试结果报告

#### F3: 向量化分析
- **输入**: 目标函数代码
- **功能**:
  - 调用编译器进行向量化分析（-fopt-info-vec-*）
  - 分析向量化失败原因
  - 识别可向量化的循环和代码段
- **输出**: 向量化分析报告

#### F4: 知识库查询与优化建议
- **输入**: 向量化分析结果
- **功能**:
  - 基于分析结果查询RVV知识库
  - 生成优化建议和代码修改方案
  - 调用LLM生成优化代码
- **输出**: 优化后的代码和说明

#### F5: 语义一致性验证
- **输入**: 原始代码 + 优化代码
- **功能**:
  - 编译两个版本的代码
  - 使用相同初始化数据运行
  - **比较 checksum 值**验证语义一致性
- **输出**: 验证报告（通过/失败 + 详情）

#### F6: 性能测试
- **输入**: 验证通过的优化代码
- **功能**:
  - 执行性能基准测试（多次运行 + 预热）
  - 比较优化前后的执行时间
  - 计算性能提升比例（speedup）
- **输出**: 性能测试报告

#### F7: 迭代优化
- **输入**: 当前优化结果
- **功能**:
  - 分析优化效果，判断是否需要继续优化
  - 基于反馈调整优化策略
  - 控制迭代次数和终止条件
- **输出**: 最终优化结果或继续优化的决策

### 3.2 流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                         输入阶段                                 │
├─────────────────────────────────────────────────────────────────┤
│  选择内置函数 / 导入自定义函数                                    │
│        │                                                         │
│        ▼                                                         │
│  [F1: 函数管理] ──> 函数代码 + 配置信息                           │
│        │                                                         │
│        ▼                                                         │
│  [F2: 测试框架] ──> 初始化测试数据                                │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         分析阶段                                 │
├─────────────────────────────────────────────────────────────────┤
│  [F3: 向量化分析]                                                │
│    │                                                             │
│    ├──> 编译器向量化报告                                         │
│    ├──> 向量化失败原因                                           │
│    └──> 优化潜力评估                                             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         优化阶段                                 │
├─────────────────────────────────────────────────────────────────┤
│  [F4: 知识库查询与优化]                                          │
│    │                                                             │
│    ├──> 查询RVV知识库                                            │
│    ├──> 生成优化建议                                             │
│    └──> LLM生成优化代码                                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    验证阶段（TSVC风格）                          │
├─────────────────────────────────────────────────────────────────┤
│  [F5: 语义一致性验证]                                            │
│    │                                                             │
│    ├──> 编译原始/优化代码                                        │
│    ├──> 使用相同初始化数据运行                                   │
│    └──> **比较 checksum 值**                                     │
│                                                                  │
│  [F6: 性能测试] (验证通过后)                                     │
│    │                                                             │
│    ├──> 预热运行 (warmup_iterations)                             │
│    ├──> 正式测试 (test_iterations x runs)                        │
│    └──> 计算平均时间和 speedup                                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         迭代决策                                 │
├─────────────────────────────────────────────────────────────────┤
│  [F7: 迭代优化]                                                  │
│    │                                                             │
│    ├──> speedup >= threshold? ──YES──> 输出最终结果              │
│    │                                                             │
│    └──> 未达标/可继续优化？                                      │
│              │                                                   │
│              └──YES──> 返回分析阶段（最多N次迭代）               │
└─────────────────────────────────────────────────────────────────┘
```

## 4. 非功能需求

### 4.1 性能需求
- 单次优化流程应在合理时间内完成（取决于LLM响应）
- 编译和测试执行应有超时控制
- 性能测试需要预热运行以减少波动

### 4.2 可靠性需求
- 编译失败、测试失败时应有清晰的错误报告
- checksum 不匹配时提供详细的差异信息
- 支持中断和恢复

### 4.3 可维护性需求
- 模块化设计，各模块职责清晰
- 完整的日志记录
- 代码符合PEP 8规范

### 4.4 可扩展性需求
- 支持添加新的测试函数
- 支持添加新的知识库
- 支持配置不同的LLM提供商
- 支持自定义测试配置

## 5. 输入输出规范

### 5.1 函数选择方式

```python
# 方式1：使用内置函数名
function_name = "VectorL2SquaredDistance"

# 方式2：使用配置文件
config_file = "configs/function_configs.json"

# 方式3：导入自定义函数
custom_function = {
    "source_file": "my_function.c",
    "function_name": "my_vector_op",
    "test_harness": "my_test.c"
}
```

### 5.2 测试配置格式

```json
{
    "function_name": "VectorL2SquaredDistance",
    "test_config": {
        "test_dimensions": [128, 512, 2048],
        "iterations": 10000,
        "warmup_iterations": 100,
        "test_runs": 5,
        "tolerance": 1e-5
    },
    "optimization_config": {
        "max_iterations": 3,
        "performance_threshold": 1.2,
        "enable_rvv_intrinsics": true
    }
}
```

### 5.3 输出结果格式

```json
{
    "function_name": "VectorL2SquaredDistance",
    "status": "success",
    "original_code": "...",
    "optimized_code": "...",
    "optimization_iterations": 2,
    "verification": {
        "semantic_check": "passed",
        "original_checksum": 12345.6789,
        "optimized_checksum": 12345.6789,
        "checksum_diff": 0.0,
        "tolerance": 1e-5
    },
    "performance": {
        "test_dimension": 512,
        "original_time_sec": 0.0523,
        "optimized_time_sec": 0.0156,
        "speedup": 3.35,
        "test_runs": 5,
        "warmup_runs": 2
    },
    "vectorization_report": {
        "original_loops_vectorized": 0,
        "optimized_loops_vectorized": 1,
        "vector_instructions_used": ["vle32.v", "vse32.v", "vfsub.vv", "vfmacc.vv"]
    }
}
```

## 6. 约束条件

### 6.1 技术约束
- 目标平台: RISC-V with Vector Extension
- 编译器: GCC with RISC-V Vector support
- Python版本: 3.9+
- 运行环境: Linux（远程服务器编译执行）

### 6.2 业务约束
- 优化不得改变函数的语义行为（checksum必须匹配）
- 最大迭代次数可配置（默认3次）
- LLM调用需要有效的API密钥
- 浮点比较使用相对容差

## 7. 模块划分

| 模块名 | 职责 | 依赖模块 |
|--------|------|----------|
| config | 配置管理 | - |
| test_functions | 测试函数库和测试框架 | config |
| input_parser | 文件解析和数据管理 | config |
| analyzer | 向量化分析 | config, test_functions |
| optimizer | 知识库查询和优化 | config, analyzer |
| validator | 语义验证和性能测试 | config, test_functions |
| orchestrator | 流程编排和迭代控制 | 所有模块 |
| llm | LLM客户端封装 | config |
| utils | 通用工具 | - |

## 8. 验收标准

### 8.1 功能验收
- [ ] 能够选择和加载内置的60个测试函数
- [ ] 能够为每个函数执行语义一致性测试（checksum验证）
- [ ] 能够为每个函数执行性能测试
- [ ] 能够执行向量化分析并生成报告
- [ ] 能够调用LLM生成优化代码
- [ ] 能够进行迭代优化
- [ ] 支持导入自定义函数

### 8.2 测试函数验收
- [ ] 所有60个函数都有对应的测试用例
- [ ] 每个测试用例包含：初始化、执行、checksum计算
- [ ] 测试框架支持多种向量维度
- [ ] 测试框架支持预热运行和多次运行

### 8.3 质量验收
- [ ] 代码符合PEP 8规范
- [ ] 所有公共函数有完整的类型注解和docstring
- [ ] 关键模块有单元测试覆盖
- [ ] Codex审计评分 ≥ 8.0

## 9. 风险识别

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| LLM生成代码质量不稳定 | 优化效果不佳 | 多轮迭代 + 验证机制 |
| 远程编译环境不稳定 | 流程中断 | 重试机制 + 超时控制 |
| checksum计算精度问题 | 误判语义一致性 | 使用相对容差 + 多维度测试 |
| 性能测试结果波动 | 误判优化效果 | 预热运行 + 多次测试取平均 |
| 半精度浮点支持不完整 | 部分函数测试失败 | 检测平台支持 + 回退策略 |

## 10. 参考资料

- 原项目: `rvv_intrinsics_optimizer`
- TSVC测试套件: `TSVC_2/`
- pgvector源码: 向量计算函数来源
- RISC-V Vector Extension 规范
- GCC向量化选项文档

---

文档版本: 2.0
创建日期: 2026-02-06
更新日期: 2026-02-06
更新内容: 添加 test_functions 模块设计，完善 TSVC 风格测试框架
