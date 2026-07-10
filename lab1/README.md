# lab1 复现说明

本目录汇总第三章相关的物理机与 QEMU 复现脚本、环境说明和结果口径。

## 目标

- 物理机侧：复现 `lab1/第三章内容.md` 中的表 3-3、表 3-4、表 3-5。
- QEMU 侧：复现表 3-6、图 3-1、表 3-7、图 3-2。

## 物理机实验

### 环境

- SSH 别名：`milkv-3`
- PostgreSQL 实例：`/home/qtt/worksapces/pg/pgBuild_ch3`
- 端口：`5433`
- 数据库：`lab3`
- 用户：`qtt`
- pgvector 源码：`/home/qtt/worksapces/lab1/pgvector`
- 数据目录：`data`（相对仓库根目录，导入脚本也会向上查找仓库级 `data/`）

### 口径

- 统一使用 `vector_l2_ops`
- 查询只返回 `id`
- QPS 只取 normal 结果
- `perf_record` / `perf_stat` 只用于热点分析，不用于 QPS
- 默认重复次数已按正文口径设为 5
- 正文提到的 3 次预热不单独写入最终结果文件；当前脚本默认保留正式测量段，避免把 warmup 混进表格数据

### 主要脚本

- `物理机测试/run_chapter3_physical_full.py`
- `物理机测试/run_chapter3_physical_sift.sh`
- `物理机测试/index_build_test.py`
- `物理机测试/search_test.py`
- `物理机测试/aggregate_chapter3_physical.py`

### 一键运行脚本

推荐使用 `物理机测试/run_chapter3_physical_full.py` 在本机编排远程完整物理机实验。该脚本在本机运行，通过 `ssh milkv-3` 控制远程物理机；不要在远程上直接运行这个 Python 编排脚本。

从项目根目录运行：

```console
python lab1/物理机测试/run_chapter3_physical_full.py
```

该脚本会自动完成：

- 同步 `物理机测试` 中的运行脚本到 `milkv-3:/home/qtt/worksapces/lab1`
- 检查远程 `pgBuild_ch3`、`lab3`、`sift_128_euclidean_vec` 和查询 SQL 口径
- 运行 `ACTION=chapter3_all`，收集 HNSW/IVF_FLAT 构建 perf、查询 normal QPS、查询 perf
- 等待远程实验结束并保存 runner 日志
- 运行 `aggregate_chapter3_physical.py`
- 验收并拉回结果到 `物理机测试/results_physical/`

默认参数等价于：

```console
python lab1/物理机测试/run_chapter3_physical_full.py \
  --ssh-host milkv-3 \
  --remote-dir /home/qtt/worksapces/lab1 \
  --action chapter3_all \
  --execution-time 60 \
  --top-k 100 \
  --query-runs 5 \
  --index-runs 5 \
  --hnsw-concurrency 1 \
  --ivfflat-concurrency 1
```

### 运行方式

完整运行并等待结果回收：

```console
python lab1/物理机测试/run_chapter3_physical_full.py
```

只启动远程任务、不等待结束：

```console
python lab1/物理机测试/run_chapter3_physical_full.py --no-wait
```

后续再次执行不带 `--no-wait` 的命令，脚本会自动接管远程正在运行的实验，等待结束、聚合、验收并拉回结果：

```console
python lab1/物理机测试/run_chapter3_physical_full.py
```

指定本地结果保存目录：

```console
python lab1/物理机测试/run_chapter3_physical_full.py --local-result-root lab1/物理机测试/results_physical
```

指定远程结果目录名：

```console
python lab1/物理机测试/run_chapter3_physical_full.py --run-name chapter3_physical_sift_full_YYYYMMDD_HHMMSS
```

如果已经确认远程脚本是最新的，可以跳过同步：

```console
python lab1/物理机测试/run_chapter3_physical_full.py --no-sync
```

默认每 60 秒检查一次远程状态；如需调整轮询间隔：

```console
python lab1/物理机测试/run_chapter3_physical_full.py --poll-seconds 30
```

如需强制启动新实验，增加 `--force-new`：

```console
python lab1/物理机测试/run_chapter3_physical_full.py --force-new
```

注意：如果远程已有物理机实验进程正在运行，脚本会拒绝同步或启动新任务，避免覆盖正在运行任务使用的脚本，也避免多个实验同时运行污染 perf/QPS。

只做参数查看：

```console
python lab1/物理机测试/run_chapter3_physical_full.py --help
```

### 结果与验收

远程结果目录：

```text
/home/qtt/worksapces/lab1/<run-name>
```

本地回收目录：

```text
lab1/物理机测试/results_physical/<run-name>
```

完整结果目录应至少包含：

- `表3-3_索引构建热点.csv`
- `表3-4_vector_l2_squared_distance指令热点.csv`
- `表3-5_索引查询热点与QPS.csv`
- `第三章物理机汇总.csv`
- `第三章物理机结果_manifest.csv`
- 原始 `.data`、`.report`、`.annotate.txt`、查询 CSV 和运行日志

脚本结束前会检查：

- 远程 runner 退出码为 0
- 表 3-3 同时包含 `HNSW` 和 `IVF_FLAT`
- 表 3-5 同时包含 `HNSW` 和 `IVF_FLAT` 的 normal QPS
- 表 3-4 存在 `vector_l2_squared_distance` 指令热点
- perf `.data` 和 report 文件数量达到完整物理机实验的最低要求

### 远程单机命令

以下命令只用于在远程 `milkv-3:/home/qtt/worksapces/lab1` 手动排查，不是推荐的一键入口。

环境检查：

```bash
ACTION=check ./run_chapter3_physical_sift.sh
```

第三章物理机结果：

```bash
ACTION=chapter3_all \
EXECUTION_TIME=60 \
TOP_K=100 \
HNSW_CONCURRENCY=1 \
IVFFLAT_CONCURRENCY=1 \
RESULT_ROOT=chapter3_physical_sift_$(date +%Y%m%d_%H%M%S) \
./run_chapter3_physical_sift.sh
```

汇总结果：

```bash
python3 aggregate_chapter3_physical.py --input chapter3_physical_sift_<timestamp>
```

### 本地静态检查

修改脚本后先运行：

```console
python -m py_compile lab1/物理机测试/run_chapter3_physical_full.py
python lab1/物理机测试/run_chapter3_physical_full.py --help
```

## QEMU 实验

### 环境

- SSH 别名：`L20x1`
- 宿主机目录：`/home/qiantiantian/riscv`
- QEMU 兼容入口：`/home/qiantiantian/riscv/qemu-9.0.2/build`
- QEMU 实际源码树：`/home/qiantiantian/riscv/src/qemu-9.2.0`
- 详细环境配置：`QEMU测试/QEMU环境配置.md`

### 当前已搭建环境

L20x1 上已按 `QEMU测试/QEMU环境配置.md` 搭建 x86、ARM、RISC-V 三台 Ubuntu 22.04 QEMU 虚拟机。三台 VM 均按第三章 QEMU 口径配置为 8 vCPU、32 GB 内存，系统登录用户为 `ubuntu`，不启用 root 远程密码登录；PostgreSQL 运行用户和实验账号为 `qtt`。

| 架构 | QEMU CPU 口径 | SSH 端口 | PostgreSQL 端口 | VM 目录 |
| --- | --- | --- | --- | --- |
| x86 | `max,avx512=on`，实验统计按 AVX2 编译口径 | `localhost:51011` | `localhost:51001` | `/home/qiantiantian/riscv/x86-qemu` |
| ARM | `cortex-a72`，NEON | `localhost:51012` | `localhost:51002` | `/home/qiantiantian/riscv/arm-qemu` |
| RISC-V | `rv64,v=true,vlen=128,elen=64,sscofpmf=true`，RVV 1.0 | `localhost:51013` | `localhost:51003` | `/home/qiantiantian/riscv/rv-qemu` |

三台 VM 内的 PostgreSQL/pgvector 统一配置如下：

| 项目 | 当前配置 |
| --- | --- |
| PostgreSQL | 16.4，源码编译安装 |
| pgvector | 0.8.0 |
| pg_stat_statements | 已安装并通过 `shared_preload_libraries` 加载 |
| PostgreSQL 安装目录 | `/home/qtt/worksapces/pg/pgBuild` |
| 数据目录 | `/home/qtt/worksapces/pg/pgBuild/data` |
| 数据库 | `lab1` |
| 数据库用户 | `qtt` |
| 时区 | `Asia/Shanghai` |
| 监听配置 | `listen_addresses='*'`，guest 内端口 `5432` |
| 主要性能参数 | `shared_buffers=4GB`、`effective_cache_size=12GB`、`max_parallel_workers=8` |

注意：`worksapces` 是现场路径中的原始拼写，脚本和日志均按该路径查找，不要改成 `workspaces`。在 VM 内直接操作 PostgreSQL 时使用 `sudo -u qtt`，例如：

```bash
cd /home/qtt/worksapces/pg/pgBuild
sudo -u qtt ./bin/psql -d lab1
sudo -u qtt ./bin/pg_ctl -D ./data -l logfile restart
```

GCC 14.1.0 使用宿主机离线包 `/home/qiantiantian/riscv/gcc-14.1.0-with-prereqs.tar.gz` 在三台 VM 内编译安装，目标路径为 `/usr/local/gcc-14`。正式运行依赖 GCC 14.1 的向量化实验前，先在三台 VM 中复核：

```bash
ssh -p 51011 ubuntu@localhost '/usr/local/gcc-14/bin/gcc --version | head -n 1'
ssh -p 51012 ubuntu@localhost '/usr/local/gcc-14/bin/gcc --version | head -n 1'
ssh -p 51013 ubuntu@localhost '/usr/local/gcc-14/bin/gcc --version | head -n 1'
```

PostgreSQL 和 pgvector 已完成基础验证，可用于数据库连通性、pgvector 扩展和不依赖新编译器的实验；完整 QEMU 向量化复现实验应在 GCC 14.1.0 复核通过后执行。

### 说明

- QEMU 侧用于复现第三章 3.4 节。
- 结果用于解释跨架构仿真差异，不替代物理机结果。

### 主要脚本

- `QEMU测试/run_vm.sh`
- `QEMU测试/run_qemu_index_builds.py`
- `QEMU测试/run_qemu_perf_analysis.py`
- `QEMU测试/aggregate_qemu_results.py`
- `QEMU测试/generate_all_figures.py`

### 常用命令

```bash
python3 QEMU测试/run_qemu_index_builds.py --help
python3 QEMU测试/run_qemu_perf_analysis.py --help
python3 QEMU测试/aggregate_qemu_results.py --help
```

## 结果说明

- 物理机结果文件以第三章三张表为目标。
- QEMU 结果文件以第三章四个仿真结果为目标。
- 若数值与正文不完全一致，只要能追溯到同一实验链路，也算可复现证据。
