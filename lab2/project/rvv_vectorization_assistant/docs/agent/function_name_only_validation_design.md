# Suite-Based Validation V2 (Function-Only) — Design

> 创建日期: 2026-02-12  
> 状态: **设计确认（V2，将替换并最终删除 V1）**

## 1. 目标与约束

### 1.1 用户体验目标

用户在测试 TSVC 函数或向量计算函数时，只输入函数名即可完成：

- 语义一致性验证（checksum 对比）
- 性能验证（时间与 speedup）
- 失败进入迭代优化链路（分析 -> 教训 -> 重试）

用户不需要提供：

- `source_file`
- `test_harness`
- `init_func` / `checksum_func`

### 1.2 核心约束

- 必须复用现有 suite（至少 `TSVC_2` 与 `vector_functions/basic_compute_functions.c`）的代码与语义规则。
- 不允许在“正常 pipeline 运行时”生成整套 harness/test program 文件。
  - 允许生成“优化代码文件”（这是 LLM 输出的载体，无法避免）。
  - 允许一次性离线生成并提交到仓库的 suite runner（例如 `runner_generated.c`）。
- V2 不需要兼容 V1；V1 相关实现后续必须删除。

## 2. 现状问题（根因）

1. 入口层强依赖 `source_file`：当前 CLI 与 orchestrator/executor 都把“单文件路径”当作必需输入，导致无法 function-only。
2. 验证链路围绕“动态生成自包含测试程序”：`validation/TestGenerator` 在每次运行时生成测试 C 文件，这是 V2 明确要去掉的做法。
3. TSVC 的 `__func__` 语义陷阱：
   - `TSVC_2/src/common.c` 的 `initialise_arrays(const char* name)` 和 `calc_checksum(const char* name)`依赖 `name` 分支。
   - kernel 中普遍使用 `initialise_arrays(__func__)` / `calc_checksum(__func__)`。
   - 任何“把 optimized 改名为 `<func>_optimized`”的做法会改变 `__func__`，从而改变初始化与 checksum 路径，导致对比无意义。

## 3. V2 总体架构

V2 的核心思想是：把“验证”从“生成测试程序并编译运行”改为“使用 suite runner + 链接期符号重定向（wrap）做 baseline/optimized 两次构建并对比”。

### 3.1 关键组件

- `SuiteRegistry`
  - 根据 `function_name`（可选 `suite`）解析到一个唯一 suite 与函数元数据（KernelSpec）。
- `SuiteRunner`（每个 suite 内置的稳定 runner）
  - 在运行时选择函数并输出统一 JSON。
- `SuiteBuildBackend`
  - 负责 baseline/optimized 两次构建、运行、收集输出并合并成统一 ValidationResult。
- `OptimizationPipeline`
  - 迭代优化逻辑保持：analysis -> optimization -> validation -> (semantic/perf analysis) -> lesson -> retry。
  - 但所有 stage 的输入从 `KernelSpec` 派生，而不是 `source_file`。

### 3.2 统一输出 JSON（Runner 输出）

每次运行（baseline 或 optimized）runner 必须向 stdout 输出一行 JSON，字段固定：

- `checksum` (number)
- `time_ns` (integer)
- `iterations` (integer)
- `warmup_runs` (integer)
- `test_runs` (integer)

验证层将 baseline/optimized 两次运行合并为：

- `original_checksum` / `optimized_checksum`
- `original_time_ns` / `optimized_time_ns`
- `speedup`

说明：

- runner 输出不需要包含 `speedup`（由上层合并计算）。
- runner 输出必须稳定、易解析，避免混入其他日志。

## 4. CLI 与配置（V2）

### 4.1 CLI（不兼容 V1）

V2 只保留与 function-only 相关的输入：

- `--function <name>`：必需
- `--suite <tsvc2|pgvector_basic|auto>`：可选，默认 `auto`（可根据 resolver 判定）
- `--max-iterations <N>`：可选
- `--target-speedup <X>`：可选
- `--output <dir>`：可选
- `--app-config <yaml>`：可选

V2 明确删除（不再支持）：

- `--source`
- `--test-harness`
- `--init-func` / `--checksum-func`
- 任何要求用户提供 `source_file` 的 config schema

### 4.2 Config（可选但推荐）

为了可复现运行，仍允许用 JSON 配置，但 schema 改为 function-only：

```json
{
  "suite": "tsvc2",
  "function_name": "s111",
  "max_iterations": 6,
  "target_speedup": 1.2,
  "validation": {
    "warmup_runs": 2,
    "test_runs": 5
  }
}
```

## 5. Suite 解析（Function Resolver）

Resolver 输入：

- `function_name`
- `suite`（可选：`auto` / 具体 suite）

Resolver 输出（KernelSpec 最小字段）：

- `suite_id`
- `function_name`
- `source_origin`（用于给 optimization stage 取“原始函数实现”）
- `build_backend_id`
- `validation_backend_id`
- `prompt_constraints`（对 LLM 输出的结构约束）

Resolver 策略（建议）：

1. 若用户指定 `suite != auto`：只在该 suite 中查找，否则报错。
2. `auto` 模式：
   - 优先 TSVC_2/nonvec：在 `TSVC_2/nonvec/<function_name>.c` 中查找（本项目约定的 TSVC 集合）
   - 再匹配 pgvector_basic：在 `vector_functions/basic_compute_functions.c` 中查找 `<function>(...)`
3. 若多个 suite 同名冲突：报错并要求用户显式 `--suite`。

## 6. TSVC_2 验证后端（核心方案）

### 6.0 TSVC kernel 集合定义（nonvec/53）

- 目标集合来自 `TSVC_2/nonvec/*.c`。
- 明确跳过 `s151` / `s152`（原因：依赖 `s151s/s152s` 等辅助符号，不属于 nonvec 最小验证集，且测试收益低）。
- 因此 V2 的 TSVC nonvec 集合固定为 **53 个 kernel**（以文件名 stem 为准）。

### 6.1 为什么必须用 wrap 而不是重命名

TSVC kernel 使用 `__func__` 驱动初始化与 checksum。重命名会改变 `__func__`，破坏语义一致性验证。

因此 optimized 构建必须做到：

- 运行路径依然“认为函数名是 `<function_name>`”
- 初始化与 checksum 路径使用 `<function_name>` 字符串

### 6.2 构建模式：two-pass（baseline 与 optimized 分开构建运行）

baseline 构建：

- 编译并链接 TSVC kernel + TSVC runner
- runner 选择 `function_name` 运行并输出 JSON

optimized 构建：

- 编译并链接 TSVC kernel + TSVC runner + optimized_impl.c
- 链接时增加 `-Wl,--wrap,<function_name>`
- 提供 `__wrap_<function_name>`，在 wrapper 内部执行优化实现并返回 checksum

### 6.3 TSVC runner（稳定文件）

runner 责任：

- 解析 `argv` 获取 `function_name`
- 调度对应 kernel（baseline）或触发被 wrap 的 kernel（optimized）
- 进行 warmup/test 多次运行与统计（建议取 median 或最小值，需在设计里明确）
- 输出严格 JSON（一行）

调度策略：

- runner 内置一个“函数名 -> 函数指针”的 dispatch 表。
- dispatch 表由离线工具从 `TSVC_2/nonvec/*.c` 抽取并生成（以文件名为准），生成结果提交到仓库。
- pipeline 运行时不生成 dispatch（满足“非每次生成文件”）。

### 6.3.1 TSVC nonvec 的 arg_info 处理（必须）

`TSVC_2/nonvec` 中有少量 kernel 通过 `func_args->arg_info` 读取参数（例如步长、阈值、结构体参数）。runner 必须：

- 为这些 kernel 在每次调用前设置确定性的 `args.arg_info` 指针
- 其他 kernel 设置 `args.arg_info = NULL`

否则会出现非确定性行为（同一进程两次调用 checksum 不一致、甚至崩溃），导致语义一致性验证失真。

### 6.4 TSVC wrapper 模板（稳定文件 + 生成的小片段）

wrapper 必须确保 TSVC 语义路径稳定：

- 显式调用 `initialise_arrays("<function_name>")`
- 使用与原 kernel 一致的循环次数/边界
- 结束后调用 `calc_checksum("<function_name>")`

建议结构（概念示例）：

```c
real_t __wrap_s111(struct args_t *func_args) {
  initialise_arrays("s111");
  gettimeofday(&func_args->t1, NULL);
  /* run optimized loop body here */
  gettimeofday(&func_args->t2, NULL);
  return calc_checksum("s111");
}
```

其中 “optimized loop body” 来自 LLM 输出的 `optimized_impl.c`（每次迭代生成）。

### 6.5 原型验证（PoC：必须先做）

在写任何 V2 Python 代码之前，必须先验证 `--wrap` 在目标工具链行为符合预期。

已完成 PoC（2026-02-12，远端 RISC-V 机器）：

- `gcc (Bianbu) 14.2.0`：`-Wl,--wrap,s111` 生效，wrapper 被调用，checksum 与 baseline 一致
- `clang (Bianbu) 18.1.8`：`-Wl,--wrap,s111` 生效，wrapper 被调用，checksum 与 baseline 一致

PoC 代码与命令参考：`poc/tsvc_wrap/README.md`

## 7. pgvector_basic 验证后端（核心方案）

目标：复用 `vector_functions/basic_compute_functions.c/.h`，避免每次生成自包含 harness。

### 7.1 runner 形态

pgvector_basic 函数签名不统一，通用的“函数指针 + 统一调用”不可行。

V2 推荐采用：

- 仓库内置单个 runner（`runner_generated.c`），为每个目标函数生成一段固定调用代码：
  - 分配/初始化输入
  - 调用函数
  - 计算 checksum
  - 计时并输出 JSON
- `runner_generated.c` 由离线工具从 `basic_compute_functions.c/.h` 提取签名并生成，生成结果提交到仓库。
- pipeline 运行时不生成 runner（满足约束）。

### 7.2 optimized 构建

同 TSVC：

- baseline：链接 `basic_compute_functions.c` + runner_generated.c
- optimized：链接 `basic_compute_functions.c` + runner_generated.c + optimized_impl.c，并通过 `--wrap=<function_name>` 将 runner 对该函数的调用重定向到 `__wrap_<function_name>`。

注意：

- 对 pgvector_basic 来说不涉及 `__func__` 语义陷阱，但 wrap 能保证“runner 调用点不变”，且实现统一。

## 8. Analysis（向量化/汇编分析）在 V2 的定位

V2 的 analysis 不再以“单源文件路径”为中心，而以 suite 构建为中心：

- TSVC_2/nonvec：以 `TSVC_2/nonvec/<function_name>.c` + `TSVC_2/src/common.c` 等为主源，使用 suite flags 编译生成向量化报告/汇编，并针对 `function_name` 做过滤分析。
- pgvector_basic：以 `vector_functions/basic_compute_functions.c` 为主源，编译生成报告/汇编并定位函数。

要求：

- analysis stage 的编译 flags 必须与 validation 使用的 flags 同源（减少偏差）。
- 将实际编译命令、stdout/stderr、产物路径写入 `results/run_artifacts/<run_id>/...`。

## 9. 迭代优化链路对接

V2 保持“失败 -> 分析 -> 教训 -> 重试”的机制，但优化输出必须满足 suite 后端的约束：

- TSVC_2：优化输出应当是可被 wrapper 调用的实现体（或 loop-body 片段），不能要求改函数名来区分 original/optimized。
- pgvector_basic：优化输出同样以 `optimized_impl.c` 形式注入，使用 wrap 进行切换。

## 10. Prompt Engineering（Function-Only / Wrapper 生成）

V2 的关键是让 LLM 明确它在生成“可插入的实现片段”或“wrapper 的可替换段”，而不是重写整个文件。

### 10.1 Function-Only（Wrapper 模式）提示词硬约束

针对 TSVC_2（强约束，避免 `__func__` 陷阱）：

- LLM 只能输出一个 C 文件片段（`opt.c`），内容必须包含且仅包含：
  - `real_t __wrap_<function_name>(struct args_t *func_args)` 的实现
  - 允许额外的 `static inline` helper（仅供 wrapper 内部使用）
- 禁止输出：
  - “替换原函数定义”的代码（不能定义 `real_t <function_name>(...)`）
  - `main()`、初始化框架、Makefile、整文件重写
  - 修改 `TSVC_2` suite 文件本体

Wrapper 模板必须显式：

- `initialise_arrays("<function_name>")`
- `gettimeofday(&func_args->t1, NULL)` / `gettimeofday(&func_args->t2, NULL)`
- `return calc_checksum("<function_name>")`（或严格匹配 suite 语义的返回值约定）

### 10.2 pgvector_basic（Wrapper 或函数体片段）

pgvector_basic 不依赖 `__func__` 分支，但为了统一后端仍建议采用 `--wrap`：

- LLM 输出 `opt.c`，实现 `__wrap_<function_name>(...)`，签名必须与原函数完全一致。
- runner 侧保持“调用点不变”，由链接器做重定向。

### 10.3 让 LLM 理解它在写 Wrapper（不是替换文件）

Prompt 必须包含三类信息（缺一不可）：

- 目标：`你正在为 <function_name> 写一个链接器 wrapper (__wrap_<function_name>)，不是重写原函数。`
- 约束：`不要改函数名/不要输出 main/不要改 suite 文件；只输出 opt.c。`
- 上下文：`给出原函数签名 + 关键循环片段 + 需要保持的语义不变量（checksum/初始化/边界条件）。`

推荐拆分为两类 prompt（减少误生成风险）：

1. `optimized_impl`（LLM 输出：**实现体**）
   - 目标：生成一个可被 wrapper 调用的实现函数，例如 `real_t optimized_impl(struct args_t *func_args)` 或 `void optimized_loop(void)`（具体由后端固定）
   - 禁止：输出 `main()`、输出整个 suite 文件、改动全局变量布局、改名 suite kernel
   - 输入：原 kernel 函数体（仅该函数），约束列表（不能用 `__func__`，必须保持 init/checksum name 字符串稳定），可用全局变量/宏列表（来自 suite 头文件）
   - 输出：只输出一个 C 函数（不带额外解释）

2. `loop_body`（LLM 输出：**内层循环体片段**，系统套模板生成 wrapper）
   - 目标：只输出 `for (int nl...)` 与内部逻辑（或更细粒度：仅 `for (int i...)`）
   - 优点：wrapper 的 init/timer/checksum 全部由系统模板固定，LLM 不会误改语义关键部分
   - 禁止：添加 `#include`、添加函数定义、改变循环边界与 step

建议优先采用 `loop_body` 方案，将 wrapper 固定化（由系统生成），LLM 只负责“可替换片段”，从而降低语义偏差与格式不稳定。

## 11. V1 删除清单（必须执行）

V2 落地后，以下 V1 相关代码/接口应删除，不做兼容层：

- CLI：
  - `main.py` 中的 `--source`/`--test-harness`/`--init-func`/`--checksum-func` 路径
  - 任何要求用户提供 `source_file` 的 config schema
- 验证链路：
  - `validation/test_generator.py`（动态生成自包含测试程序）
  - `validation/pgvector_harness.py`（动态生成 harness）
  - `orchestration/vectorization_executor.py` 中基于 `TestGenerator.generate_test_program()`/`generate_simple_test()` 的逻辑
- pipeline 输入模型：
  - `execute_analysis()` 对 `context["source_file"]` 的强依赖

说明：是否保留 `validation/execution_engine.py` 取决于 V2 最终实现形态；若 V2 改为 suite 专用 build/run 执行器，则 `ExecutionEngine` 也应删除。

## 12. 实施顺序（不考虑兼容）

1. 引入 suite registry + 新 CLI（仅 function-only）。
2. 实现 pgvector_basic runner_generated.c（离线生成并提交）+ build backend。
3. 实现 TSVC_2 runner + dispatch 表（离线生成并提交）+ wrap backend。
4. 将 orchestrator/executor 输入改为 KernelSpec（删除 source_file）。
5. 删除 V1 全部相关代码与文档入口。
