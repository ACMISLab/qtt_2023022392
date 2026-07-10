# `main.py` CLI 使用说明（入口与参数）

`main.py` 是本项目**唯一**的 CLI 入口，用于对单个函数执行「分析 → 优化 → 验证 →（可选）迭代」流水线。

## 推荐用法：只提供函数名（Function-name-only）

> 目标：TSVC/pgvector 都**不需要提供源文件/测试桩/初始化代码**，只给函数名，其余由系统自动生成/解析。
>
> **注意：所有流水线运行必须传入 `--results-csv <file.csv>`，用于追加写入本次运行摘要（配置 + 代码 + 指标）。**

### TSVC 单函数

```powershell
python main.py --suite tsvc --function s116 --results-csv results\runs.csv
```

### pgvector 单函数

```powershell
python main.py --suite pgvector --function VectorL2SquaredDistance --results-csv results\runs.csv
```

说明：
- `--suite tsvc`：从 `TSVC_2/nonvec` 体系中按函数名定位目标，并使用对应验证器。
- `--suite pgvector`：从 `vector_functions/basic_compute_functions.c` 中提取目标函数，并自动生成 pgvector 验证 harness（无需你提供 `init/main/checksum`）。

## 三种运行模式（按推荐程度排序）

1) **Suite 模式（推荐）**：`--suite {tsvc,pgvector} --function <name>`
2) **Config 模式**：`--config <config.json>`（适合批量/精细控制；仍可用 CLI 覆盖关键参数）
3) **Direct 模式**：`--source <file.c> --function <name>`（仅用于你确实要自带源码/自带 harness 的场景）

> 注：默认行为是“只对你指定的函数进行优化”，并不会要求你把整个程序/工程都提供给系统。

## 迭代与性能目标

- `--max-iterations <N>`：覆盖 `vectorization.max_iterations`（仅本次运行生效，不会写回 YAML）
- `--target-speedup <X>`：覆盖 `vectorization.target_speedup`

## LLM/模型（只传 `--model`）

如果你希望**只传一个模型名**，其余（`base_url/api_key_env/api_format/default params`）由系统按 `docs/model_configs.md` 自动填充：

```powershell
python main.py --model qwen_qwen2.5-coder-7b-instruct --suite pgvector --function VectorL2SquaredDistance --results-csv results\runs.csv
```

模型名（preset）列表见：`docs/model_configs.md`（本仓库在 `llm/model_presets.py` 内维护同名映射）。

## “组件”开关（知识库 / 分析 / 性能验证）

这些开关是 **tri-state**：只有你显式指定 `--enable-*` 或 `--disable-*` 时才覆盖 YAML；不指定则使用 YAML 默认值。

### 向量化分析

- `--enable-analysis` / `--disable-analysis`

作用：
- 开启时：执行分析阶段（编译、提取汇编/向量化信息、生成分析报告并注入提示）
- 关闭时：跳过分析阶段（更快，也适合某些源码不自包含的场景）

已知限制（TSVC）：
- `--suite tsvc` 的单 kernel 源文件本身**不是自包含 TU**；但在开启分析时，系统会自动生成一个包含 TSVC 必要类型/符号声明的 analysis TU 用于编译与汇编提取。
- 若你的远端工具链环境异常导致 analysis 仍然失败，可临时使用 `--disable-analysis` 跳过分析阶段。

### 性能验证

- `--enable-performance-test` / `--disable-performance-test`

作用：
- 开启时：验证阶段会测量 `speedup`，且在低于 `target_speedup` 时允许走 `PERFORMANCE_ANALYSIS → LESSON_EXTRACTION → 重试` 的迭代路径。
- 关闭时：不测量 `speedup`，也不会因为性能不达标触发性能驱动迭代（只做语义/编译等验证）。

同时，当启用性能验证时，系统会在**同一次函数运行**中同步记录：
- `gcc -O3` 编译的优化前/优化后性能测试时间
- `clang -O3` 编译的优化前/优化后性能测试时间  
这些数据会写入 `--results-csv`（见下文“结果 CSV”里的 `perf_*_time_ns` 字段）。

### 知识库（KB）

- `--enable-vecopt-kb` / `--disable-vecopt-kb`：启用/禁用“向量化优化知识库”（vec_opt）
- `--enable-rvv-kb` / `--disable-rvv-kb`：启用/禁用“RVV 内置函数知识库”（intrinsics allowlist/hints）

## 其它常用参数

- `--app-config <path>`：指定 YAML 配置路径（默认 `config/config.yaml`）
- `--output <dir>`：覆盖结果输出目录
- `--results-csv <file.csv>`：**必填**，将本次运行摘要追加写入 CSV（见下文“结果 CSV”）
- `--show-code`：在有优化结果时打印优化后的代码片段
- `-v/--verbose`：更详细日志
- `--health-check`：运行时依赖自检
- `--version`：版本信息

## 产物位置（哪里看结果）

- 结构化结果 JSON：`vectorization_results/vec_<timestamp>_<pid>_result.json`
- 每次运行的报告与阶段产物：`results/run_artifacts/<run_id>/report.md`
- 运行日志：`logs/session_<timestamp>_<pid>.log`

## 结果 CSV（`--results-csv` 写入内容）

每次运行结束后，会向你指定的 CSV 追加一行，核心字段包括：
- 运行配置：`run_config_json`（JSON 字符串；不包含 API key 等敏感信息）
- 优化前函数代码：`original_function_code`
- 优化后函数代码：`optimized_function_code`
- 语义是否一致：`checksum_match`
- 加速比：`speedup`（若 `--disable-performance-test` 则通常为 `0`）
- 性能计时（均为 `-O3`，且 gcc/clang/optimized 使用相同 `-march=...`）：
  - `perf_gcc_original_time_ns`：gcc 编译的优化前时间（ns）
  - `perf_clang_original_time_ns`：clang 编译的优化前时间（ns）
  - `perf_gcc_optimized_time_ns`：本方法优化后代码（gcc 编译）时间（ns）
  - `perf_clang_optimized_time_ns`：clang 编译的优化后代码时间（ns，用于对比/诊断）
- 迭代次数：`iteration_count`
- 其它：`success` / `final_stage` / `error_message` / `results_json` / `log_file` 等

## 环境变量（常见）

- `SILICONFLOW_API_KEY`：LLM API key（不要写入仓库）
- `RVV_REQUIRE_RVV_INTRINSICS=0|1`：覆盖 `vectorization.require_rvv_intrinsics`（不改 YAML 的情况下临时开/关“必须出现 __riscv_*”策略）

## 常见问题：为什么某些 `--source` 会编译“重定义”？

当你使用 `--source <file.c>` 时，如果 `file.c` 里**自带** `main/init/checksum` 等符号，而验证/生成器又按配置再生成一套同名函数，
就会在同一个 TU 里出现重复定义（redefinition）导致编译失败。

解决方式有两类：
1) **推荐**：直接用 `--suite pgvector --function VectorL2SquaredDistance`（系统会从 pgvector 源中提取函数并生成 harness，避免重复定义）。
2) 若必须用 `--config`：用 `init_func/checksum_func` 指定“引用已有函数名/提取已有实现”的配置方式，避免再生成同名函数体。
