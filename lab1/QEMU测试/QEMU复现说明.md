# QEMU 第三章结果复现说明

本文档对应 `第三章内容.md` 中 3.4 节的 QEMU 虚拟机结果。QEMU 线只用于解释跨架构仿真偏差，不作为真实硬件性能结论。

## 复现范围

需要复现的内容：

| 文章位置 | 数据来源 | 生成文件 |
| --- | --- | --- |
| 表 3-6 | NYTimes、HNSW、x86/ARM/RISC-V 的 scalar 与 vector normal 构建耗时 | `表3-6_NYTimes.csv` |
| 图 3-1 | 五数据集、HNSW/IVF_FLAT、三架构 scalar/vector normal 构建耗时计算出的加速比 | `图3-1_索引向量化加速比.csv` |
| 表 3-7 | RISC-V QEMU vector 模式宿主机侧 perf report | `表3-7_RISC-V向量化热点.csv` |
| 图 3-2 | perf report 函数分类后的阶段占比 | `各ISA执行阶段耗时占比.csv`，可用 `qemu_phase_draw.py` 绘图 |
| 表 3-8 | QEMU 源码路径分析与人工说明 | 不由脚本生成 |

normal 构建耗时用于表格和加速比；perf 只用于热点归因，不用于 QPS、构建耗时或加速比。

## 目录与入口

默认宿主机 SSH 配置名为 `L20x1`，宿主机工作目录为 `$HOME/riscv/lab1`。

首次准备或修复 L20x1 上的 QEMU 目录时，先在本地执行：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File lab1/QEMU测试/setup_l20x1_qemu_env.ps1
```

该脚本会在远程 `$HOME/riscv` 下创建/检查 `qemu-9.0.2`、`x86-qemu`、`arm-qemu`、`rv-qemu`。如需安装依赖、编译 QEMU 或下载镜像，显式追加 `-InstallDeps`、`-BuildQemu`、`-DownloadImages`、`-GenerateCloudInit`。

本地目录：

```bash
lab1/QEMU测试
lab1/pgvector
```

远程目录：

```bash
$HOME/riscv/lab1/QEMU测试
$HOME/riscv/lab1/pgvector
```

核心脚本：

| 脚本 | 作用 |
| --- | --- |
| `control_vm.py` / `run_vm.sh` | 启动、停止、查看 x86/ARM/RISC-V 三台 QEMU VM |
| `qemu_sql_templates.py` | 五数据集元信息、索引 SQL、端口映射 |
| `import_qemu_datasets.py` | 将 HDF5 train 数据导入 VM PostgreSQL |
| `run_qemu_index_builds.py` | normal 构建计时；不调用 perf |
| `run_qemu_perf_analysis.py` | 仅对 RISC-V QEMU 进程做宿主机侧 perf 归因 |
| `aggregate_qemu_results.py` | 生成表 3-6、图 3-1、表 3-7、图 3-2 所需 CSV |
| `qemu_speedup_draw.py` | 根据 `图3-1_索引向量化加速比.csv` 生成图 3-1 |
| `qemu_phase_draw.py` | 根据阶段占比 CSV 绘制图 3-2 |
| `generate_all_figures.py` | 从聚合结果目录统一生成图 3-1 和图 3-2 |
| `smoke_l20x1.sh` / `smoke_l20x1.ps1` | L20x1 最小端到端 smoke |

## 数据集映射

| 数据集 | HDF5 文件 | 表名 | 维度 | IVF_FLAT lists |
| --- | --- | --- | --- | --- |
| NYTimes | `nytimes-256-angular.hdf5` | `nytimes_256_angular` | 256 | 538 |
| SIFT1M | `sift-128-euclidean.hdf5` | `sift_128_euclidean` | 128 | 1000 |
| GloVe1M | `glove-200-angular.hdf5` | `glove_200_angular` | 200 | 1000 |
| DEEP1M | `deep-image-96-angular.hdf5` | `deep_image_96_angular` | 96 | 1000 |
| GIST1M | `gist-960-euclidean.hdf5` | `gist_960_euclidean` | 960 | 548 |

HNSW 与 IVF_FLAT 均使用：

```sql
value vector_l2_ops
```

## L20x1 Smoke

本地执行：

```bash
bash lab1/QEMU测试/smoke_l20x1.sh
```

在 Windows 上建议使用 PowerShell 版，避免 WSL/Git Bash 读取不到 Windows SSH 配置或中文路径编码异常：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File lab1/QEMU测试/smoke_l20x1.ps1
```

smoke 会做这些事：

1. 同步 `lab1/QEMU测试` 和 `lab1/pgvector` 到 `L20x1:$HOME/riscv/lab1`。
2. 检查并启动 x86、ARM、RISC-V 三台 VM。
3. 在每台 VM 内创建 `qemu_smoke_128_vec`，插入 1000 行 128 维向量。
4. 每个架构跑一次 HNSW normal 构建，不启用 perf。
5. 对 RISC-V QEMU 进程跑一次短时宿主机侧 perf。
6. 聚合结果并拉回本地 `lab1/QEMU测试/results_qemu_smoke_<timestamp>/`。

smoke 验收文件：

```text
results_all.csv
combined_index_results.csv
图3-1_索引向量化加速比.csv
表3-6_smoke等价.csv
perf/riscv_auto.data
perf/riscv_auto.report
表3-7_RISC-V向量化热点.csv
性能分析结果.csv
性能分析统计.csv
各ISA执行阶段耗时占比.csv
png/索引向量化加速比_组合.png
png/各ISA执行阶段耗时占比.png
```

如果 L20x1 没有计划中的 `$HOME/riscv`，PowerShell 版会自动把脚本同步到 `$HOME/lab1_qemu_smoke/qemu_test`，但 QEMU 本体和 VM 工作目录仍需要存在。预检失败时重点检查：

```text
$HOME/riscv/qemu-9.0.2/build/qemu-system-x86_64
$HOME/riscv/qemu-9.0.2/build/qemu-system-aarch64
$HOME/riscv/qemu-9.0.2/build/qemu-system-riscv64
$HOME/riscv/x86-qemu
$HOME/riscv/arm-qemu
$HOME/riscv/rv-qemu
```

注意：`qemu-riscv64` 这类 user-mode QEMU 不能替代本实验所需的 `qemu-system-riscv64`。如果 L20x1 只存在 `~/riscv/build/qemu-install/bin/qemu-riscv64` 或 QEMU 源码，而没有 `qemu-system-*` 与三台 VM 目录，则 smoke 会在环境预检阶段停止。这属于宿主机环境未准备完成，不属于实验脚本失败。

如果实际目录不同，可以显式指定：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File lab1/QEMU测试/smoke_l20x1.ps1 `
  -QemuBase /actual/qemu/base `
  -QemuRoot /actual/qemu/base/qemu-9.0.2
```

## Full Run

全量复现前，先确认五个数据集已导入三台 VM。若需要导入，可在 L20x1 上分别通过 VM 端口或 VM 内运行：

```bash
python3 import_qemu_datasets.py \
  --data-dir data \
  --datasets all \
  --host 127.0.0.1 \
  --port 5432 \
  --dbname lab1 \
  --user postgres \
  --drop-existing \
  --analyze
```

全量 normal 构建示例：

```bash
ssh L20x1
cd $HOME/riscv/lab1/QEMU测试
python3 run_qemu_index_builds.py \
  --local \
  --arch all \
  --datasets all \
  --index-types hnsw,ivfflat \
  --modes scalar,vector \
  --runs 5 \
  --prepare-pgvector \
  --pgvector-host-path $HOME/riscv/lab1/pgvector \
  --output-dir results_qemu_full_$(date +%Y%m%d_%H%M%S)
```

`--prepare-pgvector` 会在每个架构的 `scalar/vector` 模式切换前，将 `$HOME/riscv/lab1/pgvector` 复制到 VM 内并重新编译安装。`scalar` 使用 `-fno-tree-vectorize`，`vector` 使用对应 ISA 的向量化 flags。若 VM 已提前安装好两套可切换环境，也可以关闭该选项，但必须在记录中说明编译口径。

RISC-V perf 归因示例：

```bash
python3 run_qemu_perf_analysis.py \
  --local \
  --duration 60 \
  --output-dir results_qemu_full_<timestamp>/perf
```

聚合：

```bash
python3 aggregate_qemu_results.py \
  --input results_qemu_full_<timestamp> \
  --output-dir results_qemu_full_<timestamp>
```

绘制图 3-2：

```bash
python3 qemu_phase_draw.py \
  --input results_qemu_full_<timestamp>/各ISA执行阶段耗时占比.csv \
  --output results_qemu_full_<timestamp>/各ISA执行阶段耗时占比.png
```

绘制图 3-1：

```bash
python3 qemu_speedup_draw.py \
  --input results_qemu_full_<timestamp>/图3-1_索引向量化加速比.csv \
  --output results_qemu_full_<timestamp>/索引向量化加速比_组合.png
```

统一生成图 3-1 和图 3-2：

```bash
python3 generate_all_figures.py \
  --input-dir results_qemu_full_<timestamp>
```

生成后的图片默认位于：

```text
results_qemu_full_<timestamp>/png/索引向量化加速比_组合.png
results_qemu_full_<timestamp>/png/各ISA执行阶段耗时占比.png
```

## 注意事项

- normal 构建耗时不能与 perf 同时采集；perf 会显著改变运行时间。
- QEMU 结果用于仿真归因，不用于替代 Milk-V 物理机结果。
- full run 的 scalar/vector 模式必须对应不同 pgvector 编译口径，不能只改 CSV 标签。
- RISC-V perf 采样对象是宿主机上的 `qemu-system-riscv64` 进程，不是 VM 内 PostgreSQL 进程。
- 脚本不保存真实密码、私钥或公钥内容；需要认证时使用本机 SSH 配置和现场环境变量。

