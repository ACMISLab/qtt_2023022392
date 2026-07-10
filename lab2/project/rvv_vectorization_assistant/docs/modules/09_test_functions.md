# 模块设计文档 - test_functions（测试函数库）

## 1. 模块概述

### 1.1 职责
- 提供 60 个内置的 pgvector 向量计算函数
- 提供 TSVC 风格的测试框架（init/checksum/test 三函数模式）
- 支持语义验证（checksum 比较）
- 支持性能基准测试（预热 + 多次运行）
- 支持导入自定义函数

### 1.2 依赖
- config: 获取测试配置（测试维度、迭代次数、容差等）
- 标准库: `time.h`, `stdint.h`, `math.h`, `stdlib.h`
- 无 Python 依赖（纯 C 实现）

### 1.3 设计原则
- **TSVC 风格**: 每个函数配套 init/checksum/test 三个辅助函数
- **checksum 验证**: 通过累加结果计算 checksum，比较原始和优化版本
- **性能测试**: 预热运行 + 多次正式运行，输出 FUNC_TOTAL_TIME_NS

## 2. 60 个 pgvector 函数清单

### 2.1 单精度向量函数（20 个）

#### 距离计算（4 个）
| 函数名 | 签名 | 说明 |
|-------|------|------|
| `VectorL2SquaredDistance` | `float (int dim, float *a, float *b)` | L2 平方距离 |
| `VectorInnerProduct` | `float (int dim, float *a, float *b)` | 内积 |
| `VectorCosineSimilarity` | `float (int dim, float *a, float *b)` | 余弦相似度 |
| `VectorL1Distance` | `float (int dim, float *a, float *b)` | L1 距离 |

#### 算术运算（8 个）
| 函数名 | 签名 | 说明 |
|-------|------|------|
| `VectorAdd` | `void (int dim, float *a, float *b, float *result)` | 向量加法 |
| `VectorSub` | `void (int dim, float *a, float *b, float *result)` | 向量减法 |
| `VectorMul` | `void (int dim, float *a, float *b, float *result)` | 向量逐元素乘法 |
| `VectorDiv` | `void (int dim, float *a, float *b, float *result)` | 向量逐元素除法 |
| `VectorScale` | `void (int dim, float *a, float scalar, float *result)` | 标量乘法 |
| `VectorNorm` | `float (int dim, float *a)` | L2 范数 |
| `VectorNormalize` | `void (int dim, float *a, float *result)` | 归一化 |
| `VectorSum` | `float (int dim, float *a)` | 元素求和 |

#### 统计函数（8 个）
| 函数名 | 签名 | 说明 |
|-------|------|------|
| `VectorMean` | `float (int dim, float *a)` | 均值 |
| `VectorVariance` | `float (int dim, float *a)` | 方差 |
| `VectorStdDev` | `float (int dim, float *a)` | 标准差 |
| `VectorMin` | `float (int dim, float *a)` | 最小值 |
| `VectorMax` | `float (int dim, float *a)` | 最大值 |
| `VectorArgMin` | `int (int dim, float *a)` | 最小值索引 |
| `VectorArgMax` | `int (int dim, float *a)` | 最大值索引 |
| `VectorDot` | `float (int dim, float *a, float *b)` | 点积（同 InnerProduct） |

### 2.2 半精度向量函数（20 个）

#### 距离计算（4 个）
| 函数名 | 签名 | 说明 |
|-------|------|------|
| `HalfvecL2SquaredDistance` | `float (int dim, _Float16 *a, _Float16 *b)` | L2 平方距离 |
| `HalfvecInnerProduct` | `float (int dim, _Float16 *a, _Float16 *b)` | 内积 |
| `HalfvecCosineSimilarity` | `float (int dim, _Float16 *a, _Float16 *b)` | 余弦相似度 |
| `HalfvecL1Distance` | `float (int dim, _Float16 *a, _Float16 *b)` | L1 距离 |

#### 算术运算（8 个）
| 函数名 | 签名 | 说明 |
|-------|------|------|
| `HalfvecAdd` | `void (int dim, _Float16 *a, _Float16 *b, _Float16 *result)` | 向量加法 |
| `HalfvecSub` | `void (int dim, _Float16 *a, _Float16 *b, _Float16 *result)` | 向量减法 |
| `HalfvecMul` | `void (int dim, _Float16 *a, _Float16 *b, _Float16 *result)` | 向量逐元素乘法 |
| `HalfvecDiv` | `void (int dim, _Float16 *a, _Float16 *b, _Float16 *result)` | 向量逐元素除法 |
| `HalfvecScale` | `void (int dim, _Float16 *a, float scalar, _Float16 *result)` | 标量乘法 |
| `HalfvecNorm` | `float (int dim, _Float16 *a)` | L2 范数 |
| `HalfvecNormalize` | `void (int dim, _Float16 *a, _Float16 *result)` | 归一化 |
| `HalfvecSum` | `float (int dim, _Float16 *a)` | 元素求和 |

#### 统计函数（8 个）
| 函数名 | 签名 | 说明 |
|-------|------|------|
| `HalfvecMean` | `float (int dim, _Float16 *a)` | 均值 |
| `HalfvecVariance` | `float (int dim, _Float16 *a)` | 方差 |
| `HalfvecStdDev` | `float (int dim, _Float16 *a)` | 标准差 |
| `HalfvecMin` | `float (int dim, _Float16 *a)` | 最小值 |
| `HalfvecMax` | `float (int dim, _Float16 *a)` | 最大值 |
| `HalfvecArgMin` | `int (int dim, _Float16 *a)` | 最小值索引 |
| `HalfvecArgMax` | `int (int dim, _Float16 *a)` | 最大值索引 |
| `HalfvecDot` | `float (int dim, _Float16 *a, _Float16 *b)` | 点积 |

### 2.3 位向量函数（10 个）

| 函数名 | 签名 | 说明 |
|-------|------|------|
| `BitHammingDistance` | `int (int bytes, uint8_t *a, uint8_t *b)` | 汉明距离 |
| `BitJaccardDistance` | `float (int bytes, uint8_t *a, uint8_t *b)` | Jaccard 距离 |
| `BitAnd` | `void (int bytes, uint8_t *a, uint8_t *b, uint8_t *result)` | 按位与 |
| `BitOr` | `void (int bytes, uint8_t *a, uint8_t *b, uint8_t *result)` | 按位或 |
| `BitXor` | `void (int bytes, uint8_t *a, uint8_t *b, uint8_t *result)` | 按位异或 |
| `BitNot` | `void (int bytes, uint8_t *a, uint8_t *result)` | 按位取反 |
| `BitPopcount` | `int (int bytes, uint8_t *a)` | 位计数 |
| `BitSetBit` | `void (uint8_t *a, int idx, int val)` | 设置位 |
| `BitGetBit` | `int (uint8_t *a, int idx)` | 获取位 |
| `BitFlipBit` | `void (uint8_t *a, int idx)` | 翻转位 |

### 2.4 稀疏向量函数（10 个）

| 函数名 | 签名 | 说明 |
|-------|------|------|
| `SparseVectorDot` | `float (SparseVector *a, SparseVector *b)` | 稀疏向量点积 |
| `SparseVectorL2Distance` | `float (SparseVector *a, SparseVector *b)` | 稀疏向量 L2 距离 |
| `SparseVectorNorm` | `float (SparseVector *a)` | 稀疏向量范数 |
| `SparseVectorAdd` | `void (SparseVector *a, SparseVector *b, SparseVector *result)` | 稀疏向量加法 |
| `SparseVectorScale` | `void (SparseVector *a, float scalar, SparseVector *result)` | 稀疏向量缩放 |
| `SparseToDense` | `void (SparseVector *sparse, float *dense, int dim)` | 稀疏转稠密 |
| `DenseToSparse` | `void (float *dense, int dim, float threshold, SparseVector *result)` | 稠密转稀疏 |
| `SparseVectorNnz` | `int (SparseVector *a)` | 非零元素数量 |
| `SparseVectorSum` | `float (SparseVector *a)` | 稀疏向量元素和 |
| `SparseVectorMean` | `float (SparseVector *a)` | 稀疏向量均值 |

## 3. 目录结构

```
test_functions/
├── basic_compute_functions.c    # 60个函数实现
├── basic_compute_functions.h    # 函数声明和类型定义
├── test_harness/
│   ├── test_common.h            # 测试公共头文件
│   ├── test_common.c            # 测试公共函数实现
│   ├── tests/
│   │   ├── test_vector_distance.c    # 单精度距离函数测试
│   │   ├── test_vector_arith.c       # 单精度算术函数测试
│   │   ├── test_vector_stat.c        # 单精度统计函数测试
│   │   ├── test_halfvec_distance.c   # 半精度距离函数测试
│   │   ├── test_halfvec_arith.c      # 半精度算术函数测试
│   │   ├── test_halfvec_stat.c       # 半精度统计函数测试
│   │   ├── test_bit_funcs.c          # 位向量函数测试
│   │   └── test_sparse_funcs.c       # 稀疏向量函数测试
│   └── registry.c               # 函数注册表
├── benchmark/
│   ├── benchmark_harness.c      # 基准测试工具
│   └── Makefile                 # 编译脚本
└── configs/
    └── function_configs.json    # 函数配置文件
```

## 4. TSVC 风格测试框架

### 4.1 测试配置常量

```c
/* test_common.h */

/* 测试维度 */
#define TEST_DIM_SMALL   128
#define TEST_DIM_MEDIUM  512
#define TEST_DIM_LARGE   2048

/* 迭代次数 */
#define TEST_ITERATIONS       10000   /* 性能测试迭代次数 */
#define WARMUP_ITERATIONS     100     /* 预热迭代次数 */

/* 浮点比较容差 */
#define FLOAT_TOLERANCE   1e-5f
#define DOUBLE_TOLERANCE  1e-10
#define HALF_TOLERANCE    1e-3f   /* 半精度容差较大 */

/* 随机种子（保证可重复性） */
#define TEST_RANDOM_SEED  12345
```

### 4.2 测试结果结构

```c
/* test_common.h */

typedef struct test_result_t {
    double checksum;             /* 校验和 */
    long long time_ns;           /* 执行时间（纳秒） */
    int passed;                  /* 是否通过 */
    char error_msg[256];         /* 错误信息 */
} test_result_t;
```

### 4.3 三函数模式（init/checksum/test）

每个测试函数需要配套三个辅助函数：

```c
/**
 * init_<function_name> - 初始化测试数据
 * 使用固定随机种子，保证可重复性
 */
void init_VectorL2SquaredDistance(int dim);

/**
 * checksum_<function_name> - 计算 checksum
 * 调用被测函数并返回结果作为 checksum
 */
float checksum_VectorL2SquaredDistance(void);

/**
 * test_<function_name> - 执行测试
 * 返回执行时间和结果
 */
test_result_t test_VectorL2SquaredDistance(int iterations);
```

### 4.4 init 函数实现示例

```c
/* 全局测试数据 */
static float *g_vec_a = NULL;
static float *g_vec_b = NULL;
static int g_dim = 0;

void init_VectorL2SquaredDistance(int dim) {
    g_dim = dim;

    /* 分配对齐内存 */
    g_vec_a = (float*)aligned_alloc(64, dim * sizeof(float));
    g_vec_b = (float*)aligned_alloc(64, dim * sizeof(float));

    /* 使用固定种子初始化 */
    srand(TEST_RANDOM_SEED);
    for (int i = 0; i < dim; i++) {
        g_vec_a[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        g_vec_b[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    }
}
```

### 4.5 checksum 函数实现示例

```c
float checksum_VectorL2SquaredDistance(void) {
    /* 调用被测函数，返回结果作为 checksum */
    return VectorL2SquaredDistance(g_dim, g_vec_a, g_vec_b);
}
```

### 4.6 test 函数实现示例

```c
test_result_t test_VectorL2SquaredDistance(int iterations) {
    test_result_t result = {0};

    /* 计算 checksum */
    result.checksum = checksum_VectorL2SquaredDistance();

    /* 性能测试 */
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    for (int i = 0; i < iterations; i++) {
        VectorL2SquaredDistance(g_dim, g_vec_a, g_vec_b);
    }

    clock_gettime(CLOCK_MONOTONIC, &end);

    result.time_ns = (end.tv_sec - start.tv_sec) * 1000000000LL +
                     (end.tv_nsec - start.tv_nsec);
    result.passed = 1;

    return result;
}
```

## 5. 语义测试程序模板

### 5.1 checksum 输出格式

语义测试程序只输出一行 checksum 值：

```c
/* 语义测试程序模板 */
#include <stdio.h>
#include <stdlib.h>
#include "basic_compute_functions.h"
#include "test_common.h"

int main(void) {
    /* 初始化测试数据 */
    init_VectorL2SquaredDistance(TEST_DIM_MEDIUM);

    /* 计算 checksum */
    float checksum = checksum_VectorL2SquaredDistance();

    /* 输出 checksum（使用高精度格式） */
    printf("CHECKSUM:%.10e\n", checksum);

    return 0;
}
```

输出示例：
```
CHECKSUM:1.2345678901e+02
```

### 5.2 checksum 比较方法

```c
/**
 * 比较两个 checksum 值
 * 使用相对容差进行比较
 */
int compare_checksum(double original, double optimized, double tolerance) {
    double max_val = fmax(fabs(original), fabs(optimized));
    if (max_val < 1e-10) {
        /* 两个值都接近零 */
        return fabs(original - optimized) < tolerance;
    }
    /* 相对误差比较 */
    double relative_error = fabs(original - optimized) / max_val;
    return relative_error < tolerance;
}
```

## 6. 性能测试程序模板

### 6.1 FUNC_TOTAL_TIME_NS 输出格式

性能测试程序只输出一行总执行时间：

```c
/* 性能测试程序模板 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "basic_compute_functions.h"
#include "test_common.h"

static inline long long monotonic_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + (long long)ts.tv_nsec;
}

int main(void) {
    const int iterations = TEST_ITERATIONS;
    const int warmup = WARMUP_ITERATIONS;

    /* 初始化测试数据 */
    init_VectorL2SquaredDistance(TEST_DIM_MEDIUM);

    /* 预热运行 */
    for (int i = 0; i < warmup; i++) {
        VectorL2SquaredDistance(g_dim, g_vec_a, g_vec_b);
    }

    /* 正式测试 */
    long long start = monotonic_time_ns();
    for (int i = 0; i < iterations; i++) {
        VectorL2SquaredDistance(g_dim, g_vec_a, g_vec_b);
    }
    long long end = monotonic_time_ns();

    /* 输出总时间（纳秒） */
    printf("FUNC_TOTAL_TIME_NS:%lld\n", (end - start));

    return 0;
}
```

输出示例：
```
FUNC_TOTAL_TIME_NS:123456789
```

### 6.2 加速比计算

```python
# Python 端解析和计算
def parse_time_output(output: str) -> int:
    """解析 FUNC_TOTAL_TIME_NS 输出"""
    for line in output.strip().split('\n'):
        if line.startswith('FUNC_TOTAL_TIME_NS:'):
            return int(line.split(':')[1])
    raise ValueError("未找到 FUNC_TOTAL_TIME_NS 输出")

def calculate_speedup(original_ns: int, optimized_ns: int) -> float:
    """计算加速比"""
    if optimized_ns <= 0:
        return 0.0
    return original_ns / optimized_ns
```

## 7. 函数配置文件

### 7.1 function_configs.json 格式

```json
{
  "version": "1.0",
  "functions": [
    {
      "name": "VectorL2SquaredDistance",
      "category": "vector_distance",
      "return_type": "float",
      "params": "int dim, float *a, float *b",
      "description": "计算两个单精度向量的 L2 平方距离",
      "init_func": "init_VectorL2SquaredDistance",
      "checksum_func": "checksum_VectorL2SquaredDistance",
      "test_func": "test_VectorL2SquaredDistance",
      "tolerance": 1e-5,
      "default_dim": 512
    },
    {
      "name": "HalfvecL2SquaredDistance",
      "category": "halfvec_distance",
      "return_type": "float",
      "params": "int dim, _Float16 *a, _Float16 *b",
      "description": "计算两个半精度向量的 L2 平方距离",
      "init_func": "init_HalfvecL2SquaredDistance",
      "checksum_func": "checksum_HalfvecL2SquaredDistance",
      "test_func": "test_HalfvecL2SquaredDistance",
      "tolerance": 1e-3,
      "default_dim": 512
    }
  ]
}
```

### 7.2 函数类别

| 类别 ID | 类别名称 | 函数数量 |
|--------|---------|---------|
| `vector_distance` | 单精度距离计算 | 4 |
| `vector_arith` | 单精度算术运算 | 8 |
| `vector_stat` | 单精度统计函数 | 8 |
| `halfvec_distance` | 半精度距离计算 | 4 |
| `halfvec_arith` | 半精度算术运算 | 8 |
| `halfvec_stat` | 半精度统计函数 | 8 |
| `bit_funcs` | 位向量函数 | 10 |
| `sparse_funcs` | 稀疏向量函数 | 10 |

## 8. 基准测试工具

### 8.1 benchmark_harness.c

```c
/* benchmark/benchmark_harness.c */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "test_common.h"

void print_usage(const char *prog) {
    printf("Usage: %s <function_name> [options]\n", prog);
    printf("Options:\n");
    printf("  --dim N         Test dimension (default: %d)\n", TEST_DIM_MEDIUM);
    printf("  --iters N       Iterations (default: %d)\n", TEST_ITERATIONS);
    printf("  --warmup N      Warmup iterations (default: %d)\n", WARMUP_ITERATIONS);
    printf("  --list          List all available functions\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    /* 解析参数 */
    const char *func_name = NULL;
    int dimension = TEST_DIM_MEDIUM;
    int iterations = TEST_ITERATIONS;
    int warmup = WARMUP_ITERATIONS;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--list") == 0) {
            /* 列出所有函数 */
            printf("Available functions (60 total):\n");
            /* ... 输出函数列表 ... */
            return 0;
        } else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
            dimension = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            func_name = argv[i];
        }
    }

    if (func_name == NULL) {
        fprintf(stderr, "Error: No function name specified\n");
        return 1;
    }

    /* 查找并执行测试 */
    /* ... 函数查找和执行逻辑 ... */

    return 0;
}
```

### 8.2 Makefile

```makefile
# benchmark/Makefile

CC = riscv64-unknown-linux-gnu-gcc
CFLAGS = -O3 -march=rv64gcv_zvfh -mabi=lp64d
INCLUDES = -I.. -I../test_harness

SRCS = benchmark_harness.c \
       ../basic_compute_functions.c \
       ../test_harness/test_common.c

benchmark: $(SRCS)
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ $^ -lm

clean:
	rm -f benchmark
```

## 9. 与 validator 模块集成

### 9.1 语义验证流程

```
1. validator 调用 test_generator 生成语义测试程序
2. 测试程序调用 init_<func> 初始化数据
3. 测试程序调用 checksum_<func> 计算 checksum
4. 测试程序输出 CHECKSUM:<value>
5. validator 比较原始版本和优化版本的 checksum
6. 使用相对容差判断是否语义一致
```

### 9.2 性能验证流程

```
1. validator 调用 test_generator 生成性能测试程序
2. 测试程序调用 init_<func> 初始化数据
3. 测试程序执行预热运行
4. 测试程序执行正式测试并计时
5. 测试程序输出 FUNC_TOTAL_TIME_NS:<ns>
6. validator 比较原始版本和优化版本的执行时间
7. 计算加速比 = original_time / optimized_time
```

## 10. 使用示例

### 10.1 Python 端调用

```python
from input_parser import FunctionLoader
from validator import ValidationManager

# 获取函数信息
loader = FunctionLoader()
func_info = loader.get_builtin_function_info("VectorL2SquaredDistance")

print(f"函数名: {func_info['name']}")
print(f"类别: {func_info['category']}")
print(f"init 函数: {func_info['init_func']}")
print(f"checksum 函数: {func_info['checksum_func']}")

# 执行验证
validator = ValidationManager()
result = validator.validate(
    original_code=original_code,
    optimized_code=optimized_code,
    function_name="VectorL2SquaredDistance",
    test_init_func="init_VectorL2SquaredDistance",
    test_checksum_func="checksum_VectorL2SquaredDistance",
)

if result.semantic_passed and result.performance_passed:
    print(f"验证通过，加速比: {result.performance_result.speedup:.2f}x")
```

### 10.2 命令行使用

```bash
# 列出所有函数
./benchmark --list

# 测试单个函数
./benchmark VectorL2SquaredDistance --dim 512 --iters 10000

# 输出
FUNC_TOTAL_TIME_NS:123456789
```

---

文档版本: 3.0
创建日期: 2026-02-06
更新日期: 2026-02-08
更新内容:
- 与 requirements.md 对齐
- 添加完整的 60 个 pgvector 函数清单
- 使用 TSVC 风格 checksum 验证（替换 INPUT/TEST_CASE 标记）
- 添加 init/checksum/test 三函数模式详细说明
- 简化输出格式（CHECKSUM 和 FUNC_TOTAL_TIME_NS）
- 添加与 validator 模块的集成说明
