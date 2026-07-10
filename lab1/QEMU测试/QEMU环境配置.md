# QEMU 虚拟机实验环境配置

本文档说明第三章 QEMU 实验线的环境搭建、镜像准备、虚拟机启动、GCC 14.1、PostgreSQL 16.4、pgvector 0.8.0、数据导入与 perf 调试符号配置。实验目标是在同一宿主机 QEMU 9.0.2 环境中搭建 x86、ARM、RISC-V 三个 Ubuntu 22.04 虚拟机，并在一致软件栈下对比 x86 AVX2、ARM NEON 与 RISC-V RVV 1.0 的索引构建表现。

本文配置以 `lab1/第三章内容.md` 的 QEMU 相关环境为准。原始手工命令使用 `/remote-home`，当前仓库自动化脚本默认使用 `$HOME/riscv`；两者只差根目录。下文统一用 `QEMU_BASE` 表示宿主机工作根目录：

```bash
# 与仓库脚本默认一致
export QEMU_BASE="$HOME/riscv"

# 如复用原始实验命令，可改为：
# export QEMU_BASE="/remote-home"

export QEMU_ROOT="$QEMU_BASE/qemu-9.0.2"
```

L20x1 现场实际目录是 `/home/qiantiantian/riscv`，因此本文里的 `$QEMU_BASE` 默认就对应这个路径。`$QEMU_BASE/qemu-9.0.2` 是兼容入口，实际 QEMU 源码树位于 `$QEMU_BASE/src/qemu-9.2.0`。若直接执行宿主机侧 QEMU，先补上动态库路径：

```bash
export LD_LIBRARY_PATH="$QEMU_BASE/host-deps/root/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
```

## 第三章基准配置

| 项目            | 配置                                  |
| --------------- | ------------------------------------- |
| 宿主机 CPU      | Intel Xeon Gold 5220，2.20 GHz，72 核 |
| 宿主机内存      | 256 GB DDR4                           |
| 宿主机系统      | Ubuntu 22.04 LTS                      |
| 仿真器          | QEMU 9.0.2                            |
| 虚拟机系统      | Ubuntu 22.04                          |
| 虚拟机规格      | 每台 8 核，32 GB 内存                 |
| 向量位宽口径    | 128-bit                               |
| x86 向量扩展    | AVX2                                  |
| ARM 向量扩展    | NEON                                  |
| RISC-V 向量扩展 | RVV 1.0                               |
| 编译器          | GCC 14.1.0                            |
| 数据库          | PostgreSQL 16.4                       |
| 向量扩展        | pgvector 0.8.0                        |

端口映射：

| 架构   | SSH                                 | PostgreSQL                            |
| ------ | ----------------------------------- | ------------------------------------- |
| x86    | `localhost:51011` -> guest `22` | `localhost:51001` -> guest `5432` |
| ARM    | `localhost:51012` -> guest `22` | `localhost:51002` -> guest `5432` |
| RISC-V | `localhost:51013` -> guest `22` | `localhost:51003` -> guest `5432` |

目录约定：

| 项目                | 默认路径                                 |
| ------------------- | ---------------------------------------- |
| 宿主机工作目录      | `$QEMU_BASE`                           |
| QEMU 源码/构建目录  | `$QEMU_ROOT`                           |
| x86 VM              | `$QEMU_BASE/x86-qemu`                  |
| ARM VM              | `$QEMU_BASE/arm-qemu`                  |
| RISC-V VM           | `$QEMU_BASE/rv-qemu`                   |
| PostgreSQL 安装路径 | `/home/qtt/worksapces/pg/pgBuild`      |
| PostgreSQL 数据目录 | `/home/qtt/worksapces/pg/pgBuild/data` |

说明：原始实验记录中 PostgreSQL 路径拼写为 `worksapces`，本文保留该拼写，避免和已有脚本、日志路径不一致。

## 自动化入口

当前仓库提供了 QEMU 宿主机准备与 VM 控制脚本，默认以 SSH 配置名 `L20x1` 作为远程宿主机入口：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File lab1/QEMU测试/setup_l20x1_qemu_env.ps1
```

该脚本会把远程布局准备为：

```text
$HOME/riscv/qemu-9.0.2/build/qemu-system-x86_64
$HOME/riscv/qemu-9.0.2/build/qemu-system-aarch64
$HOME/riscv/qemu-9.0.2/build/qemu-system-riscv64
$HOME/riscv/x86-qemu
$HOME/riscv/arm-qemu
$HOME/riscv/rv-qemu
```

如需安装依赖、编译 QEMU、下载镜像或生成 cloud-init，显式追加参数：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File lab1/QEMU测试/setup_l20x1_qemu_env.ps1 `
  -InstallDeps -BuildQemu -DownloadImages -GenerateCloudInit
```

Linux 宿主机上可直接运行：

```bash
cd lab1/QEMU测试
bash setup_qemu_riscv_env.sh --root "$QEMU_BASE" --install-deps --build-qemu --download-images --generate-cloud-init
```

查看或启动 VM：

```bash
cd lab1/QEMU测试
./run_vm.sh status --arch all
./run_vm.sh start --arch all
```

如果仍使用历史 `/remote-home` 布局：

```bash
RISCV_ROOT=/remote-home BASE_DIR=/remote-home QEMU_ROOT=/remote-home/qemu-9.0.2 ./run_vm.sh status --arch all
```

## 宿主机准备

安装 QEMU 与镜像制作依赖：

```bash
sudo apt update
sudo apt install -y \
  cloud-image-utils vim-gtk opensbi qemu-system-misc u-boot-qemu \
  gzip qemu-efi qemu-system-x86 wget ca-certificates \
  ninja-build meson pkg-config libglib2.0-dev libpixman-1-dev
```

准备目录并解压 QEMU 9.0.2：

```bash
mkdir -p "$QEMU_BASE"
cd "$QEMU_BASE"
tar -xf qemu-9.0.2.tar.gz
mkdir -p x86-qemu arm-qemu rv-qemu
```

从源码编译 system-mode QEMU：

```bash
cd "$QEMU_ROOT"
./configure --target-list=x86_64-softmmu,aarch64-softmmu,riscv64-softmmu
make -j"$(nproc)"
```

检查关键二进制：

```bash
test -x "$QEMU_ROOT/build/qemu-system-x86_64"
test -x "$QEMU_ROOT/build/qemu-system-aarch64"
test -x "$QEMU_ROOT/build/qemu-system-riscv64"
test -x "$QEMU_ROOT/build/qemu-img"
```

注意：`qemu-riscv64` 是 user-mode QEMU，不能替代本实验需要的 `qemu-system-riscv64`。

## cloud-init 用户数据

x86 与 ARM 使用 Ubuntu cloud image，需要用 cloud-init 注入 SSH 公钥。不要在仓库中保存私钥、真实密码或完整公钥。

L20x1 上三台 VM 的系统登录用户统一使用 `ubuntu`，数据库所有者和实验账号统一使用 `qtt`。

在 x86 VM 目录创建 `user-data`：

```bash
cd "$QEMU_BASE/x86-qemu"
PUBKEY="$(cat ~/.ssh/id_rsa.pub)"
cat > user-data <<EOF
#cloud-config
users:
  - name: ubuntu
    ssh_authorized_keys:
      - ${PUBKEY}
    sudo: ['ALL=(ALL) NOPASSWD:ALL']
    groups: sudo
    shell: /bin/bash
  - name: root
    ssh_authorized_keys:
      - ${PUBKEY}
    shell: /bin/bash
ssh_pwauth: false
disable_root: false
EOF
cloud-localds user-data.img user-data
```

ARM 复用该 cloud-init 镜像：

```bash
cp "$QEMU_BASE/x86-qemu/user-data.img" "$QEMU_BASE/arm-qemu/user-data.img"
```

也可以用仓库脚本生成：

```bash
python3 lab1/QEMU测试/control_vm.py gen-user-data \
  --ssh-key ~/.ssh/id_rsa.pub \
  --user-data "$QEMU_BASE/x86-qemu/user-data"

python3 lab1/QEMU测试/control_vm.py cloud-localds \
  --user-data "$QEMU_BASE/x86-qemu/user-data" \
  --user-data-img "$QEMU_BASE/x86-qemu/user-data.img"
```

## x86 镜像配置

下载 Ubuntu 22.04 cloud image：

```bash
cd "$QEMU_BASE/x86-qemu"
wget https://cloud-images.ubuntu.com/jammy/current/jammy-server-cloudimg-amd64.img
```

扩容磁盘到 150 GB：

```bash
"$QEMU_ROOT/build/qemu-img" resize jammy-server-cloudimg-amd64.img 150G
```

首次初始化启动：

```bash
"$QEMU_ROOT/build/qemu-system-x86_64" \
  -L "$QEMU_ROOT/pc-bios" \
  -cpu max \
  -m 32G \
  -smp 8,sockets=1,cores=8,threads=1 \
  -nographic \
  -drive file=jammy-server-cloudimg-amd64.img,format=qcow2 \
  -drive file=user-data.img,format=raw,if=virtio \
  -netdev user,id=net0,hostfwd=tcp::51001-:5432,hostfwd=tcp::51011-:22 \
  -device virtio-net-pci,netdev=net0
```

日常启动脚本 `start.sh`：

```bash
#!/usr/bin/env bash
set -euo pipefail

QEMU_ROOT="${QEMU_ROOT:-$HOME/riscv/qemu-9.0.2}"
QEMU_BIN="${QEMU_ROOT}/build/qemu-system-x86_64"
CPU="${CPU:-max,avx512=on}"
MEMORY="${MEMORY:-32G}"
SMP="${SMP:-8,sockets=1,cores=8,threads=1}"
LOG_FILE="${LOG_FILE:-qemu_x86.log}"

nohup "$QEMU_BIN" \
  -L "${QEMU_ROOT}/pc-bios" \
  -cpu "$CPU" \
  -m "$MEMORY" \
  -smp "$SMP" \
  -nographic \
  -drive file=jammy-server-cloudimg-amd64.img,format=qcow2,if=virtio \
  -netdev user,id=net0,hostfwd=tcp::51001-:5432,hostfwd=tcp::51011-:22 \
  -device virtio-net-pci,netdev=net0 > "$LOG_FILE" 2>&1 &

echo $! > x86.pid
echo "QEMU x86 started, pid=$(cat x86.pid), log=${LOG_FILE}"
```

连接：

```bash
ssh -p 51011 ubuntu@localhost
```

第三章分析按 AVX2 口径统计。虽然启动脚本可暴露更宽的 x86 CPU 能力，pgvector 向量化实验编译时应使用 `OPTFLAGS=-mavx2`，见后文 pgvector 编译配置。

## ARM 镜像配置

下载 Ubuntu 22.04 cloud image 与 ARM UEFI 固件：

```bash
cd "$QEMU_BASE/arm-qemu"
wget https://cloud-images.ubuntu.com/jammy/current/jammy-server-cloudimg-arm64.img
wget https://releases.linaro.org/components/kernel/uefi-linaro/latest/release/qemu64/QEMU_EFI.fd
cp "$QEMU_BASE/x86-qemu/user-data.img" user-data.img
```

扩容磁盘到 150 GB：

```bash
"$QEMU_ROOT/build/qemu-img" resize jammy-server-cloudimg-arm64.img 150G
```

首次初始化启动：

```bash
"$QEMU_ROOT/build/qemu-system-aarch64" \
  -L "$QEMU_ROOT/pc-bios" \
  -machine virt \
  -cpu cortex-a72 \
  -m 32G \
  -smp 8,sockets=1,cores=8,threads=1 \
  -nographic \
  -drive file=jammy-server-cloudimg-arm64.img,format=qcow2,if=virtio \
  -drive file=user-data.img,format=raw,if=virtio \
  -netdev user,id=net0,hostfwd=tcp::51002-:5432,hostfwd=tcp::51012-:22 \
  -device virtio-net-device,netdev=net0 \
  -bios QEMU_EFI.fd
```

日常启动脚本 `start.sh`：

```bash
#!/usr/bin/env bash
set -euo pipefail

QEMU_ROOT="${QEMU_ROOT:-$HOME/riscv/qemu-9.0.2}"
QEMU_BIN="${QEMU_ROOT}/build/qemu-system-aarch64"
CPU="${CPU:-cortex-a72}"
MEMORY="${MEMORY:-32G}"
SMP="${SMP:-8,sockets=1,cores=8,threads=1}"
LOG_FILE="${LOG_FILE:-qemu_aarch64.log}"

nohup "$QEMU_BIN" \
  -machine virt \
  -cpu "$CPU" \
  -m "$MEMORY" \
  -smp "$SMP" \
  -nographic \
  -bios QEMU_EFI.fd \
  -drive file=jammy-server-cloudimg-arm64.img,format=qcow2,if=virtio \
  -netdev user,id=net0,hostfwd=tcp::51002-:5432,hostfwd=tcp::51012-:22 \
  -device virtio-net-device,netdev=net0 > "$LOG_FILE" 2>&1 &

echo $! > arm.pid
echo "QEMU AArch64 started, pid=$(cat arm.pid), log=${LOG_FILE}"
```

连接：

```bash
ssh -p 51012 ubuntu@localhost
```

## RISC-V 镜像配置

RISC-V 使用 Ubuntu 22.04.5 live-server 安装镜像与单独的 256 GB raw 磁盘。

下载并解压安装镜像：

```bash
cd "$QEMU_BASE/rv-qemu"
wget https://cdimage.ubuntu.com/releases/22.04/release/ubuntu-22.04.5-live-server-riscv64.img.gz
gzip -d ubuntu-22.04.5-live-server-riscv64.img.gz
```

创建 256 GB 数据盘：

```bash
dd if=/dev/zero bs=1M of=disk count=1 seek=262143

# 或：
# "$QEMU_ROOT/build/qemu-img" create -f raw disk 256G
```

安装启动命令：

```bash
"$QEMU_ROOT/build/qemu-system-riscv64" \
  -machine virt -m 32G -smp cpus=8 \
  -cpu rv64,v=true,sscofpmf=true \
  -nographic \
  -L "$QEMU_ROOT/pc-bios" \
  -bios /usr/lib/riscv64-linux-gnu/opensbi/generic/fw_jump.bin \
  -kernel /usr/lib/u-boot/qemu-riscv64_smode/u-boot.bin \
  -netdev user,id=net0 \
  -device virtio-net-device,netdev=net0 \
  -drive file=ubuntu-22.04.5-live-server-riscv64.img,format=raw,if=virtio \
  -drive file=disk,format=raw,if=virtio \
  -device virtio-rng-pci
```

安装过程中按现场需要设置普通用户和密码。若要直接复用仓库脚本，建议用户名保持为 `ubuntu`；若使用原始记录中的 `qtt`/`123456`，运行脚本时需要设置 `QEMU_VM_USER=qtt` 或传入 `--vm-user qtt`。

安装完成后的日常启动脚本 `start.sh`：

```bash
#!/usr/bin/env bash
set -euo pipefail

QEMU_ROOT="${QEMU_ROOT:-$HOME/riscv/qemu-9.0.2}"
QEMU_BIN="${QEMU_ROOT}/build/qemu-system-riscv64"
CPU="${CPU:-rv64,v=true,sscofpmf=true}"
MEMORY="${MEMORY:-32G}"
SMP="${SMP:-8,sockets=1,cores=8,threads=1}"
LOG_FILE="${LOG_FILE:-qemu_riscv64.log}"

nohup "$QEMU_BIN" \
  -L "${QEMU_ROOT}/pc-bios" \
  -machine virt \
  -cpu "$CPU" \
  -m "$MEMORY" \
  -smp "$SMP" \
  -nographic \
  -bios /usr/lib/riscv64-linux-gnu/opensbi/generic/fw_jump.bin \
  -kernel /usr/lib/u-boot/qemu-riscv64_smode/u-boot.bin \
  -netdev user,id=net0,hostfwd=tcp::51003-:5432,hostfwd=tcp::51013-:22 \
  -device virtio-net-device,netdev=net0 \
  -drive file=disk,format=raw,if=virtio \
  -device virtio-rng-pci > "$LOG_FILE" 2>&1 &

echo $! > rv.pid
echo "QEMU RISC-V started, pid=$(cat rv.pid), log=${LOG_FILE}"
```

连接：

```bash
ssh -p 51013 ubuntu@localhost
```

RISC-V VM 必须启用 RVV 1.0。实验记录采用：

```bash
-cpu rv64,v=true,sscofpmf=true
```

如需在 QEMU 命令行中显式锁定 128-bit RVV 位宽，可使用：

```bash
-cpu rv64,v=true,vlen=128,elen=64,sscofpmf=true
```

## 虚拟机基础配置

以下步骤在三个 VM 内分别执行。

安装常用工具：

```bash
sudo apt update
sudo apt install -y build-essential git wget curl vim cmake pkg-config ca-certificates
```

可按需要切换 Ubuntu 22.04 阿里源：

```bash
sudo cp /etc/apt/sources.list /etc/apt/sources.list.bak
sudo tee /etc/apt/sources.list >/dev/null <<'EOF'
deb http://mirrors.aliyun.com/ubuntu/ jammy main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ jammy-security main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy-security main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ jammy-updates main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy-updates main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ jammy-proposed main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy-proposed main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ jammy-backports main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy-backports main restricted universe multiverse
EOF
sudo apt update
```

如需允许 root 远程密码登录，仅在隔离实验网络中启用：

L20x1 当前不启用 root 远程密码登录，系统管理统一通过 `ubuntu` + `sudo` 完成；PostgreSQL 仍由 `qtt` 账户管理。

```bash
sudo passwd root
sudo sed -i 's/^#\?PermitRootLogin .*/PermitRootLogin yes/' /etc/ssh/sshd_config
sudo systemctl restart sshd || sudo systemctl restart ssh
```

## GCC 14.1 编译安装

以下步骤在三个 VM 内分别执行。

安装依赖：

```bash
sudo apt update
sudo apt install -y build-essential libgmp-dev libmpfr-dev libmpc-dev libisl-dev zlib1g-dev
```

ARM 如需额外交叉相关依赖：

```bash
sudo apt-get install -y libc6-dev-armhf-cross
```

下载源码并准备构建目录：

```bash
cd /tmp
wget http://ftp.gnu.org/gnu/gcc/gcc-14.1.0/gcc-14.1.0.tar.gz
tar -xvzf gcc-14.1.0.tar.gz
cd gcc-14.1.0
./contrib/download_prerequisites
mkdir build
cd build
```

L20x1 推荐先在宿主机准备 `gcc-14.1.0-with-prereqs.tar.gz`，再分发到三台 VM，避免每台 VM 重复联网拉依赖。当前宿主机上已准备好的离线包位于 `/home/qiantiantian/riscv/gcc-14.1.0-with-prereqs.tar.gz`。

x86/ARM 配置：

```bash
../configure --prefix=/usr/local/gcc-14 \
  --enable-languages=c,c++ \
  --disable-multilib
```

RISC-V 配置：

```bash
../configure --prefix=/usr/local/gcc-14 \
  --enable-languages=c,c++ \
  --disable-multilib \
  --with-arch=rv64imafdcv_zicbom_zicboz_zicntr_zicond_zicsr_zifencei_zihintntl_zihintpause_zihpm_zawrs_zfa_zfh_zfhmin_zca_zcb_zcd_zba_zbb_zbc_zbs_zve32f_zve32x_zve64d_zve64f_zve64x_zvfh_zvfhmin_sscofpmf_sstc_svinval_svnapot_svpbmt \
  --with-abi=lp64d
```

编译安装：

```bash
nohup make -j"$(nproc)" > build.log 2> error.log &
wait
sudo make install -j"$(nproc)"
```

如果 ARM 构建失败，可先查看 libgcc 配置错误：

```bash
grep -i error /tmp/gcc-14.1.0/build/arm-linux-gnueabihf/libgcc/config.log
```

配置环境变量：

```bash
cat >> ~/.bashrc <<'EOF'
export PATH=/usr/local/gcc-14/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/gcc-14/lib64:$LD_LIBRARY_PATH
EOF
source ~/.bashrc
gcc --version
```

验证版本应显示 `gcc (GCC) 14.1.0`。

## PostgreSQL 16.4 编译安装

以下步骤在三个 VM 内分别执行。原始实验使用源码编译 PostgreSQL，并打开调试信息、依赖跟踪与断言，便于 perf/annotate 归因。

安装依赖：

```bash
sudo apt update
sudo apt install -y \
  build-essential libreadline-dev zlib1g-dev flex bison \
  libxml2-dev libxslt-dev libssl-dev libsystemd-dev libicu-dev \
  python3-dev tcl-dev libperl-dev
```

创建实验用户与目录：

```bash
sudo groupadd -f qtt
id qtt >/dev/null 2>&1 || sudo useradd -m -g qtt -s /bin/bash qtt
sudo mkdir -p /home/qtt/worksapces/pg
sudo chown -R qtt:qtt /home/qtt/worksapces
```

下载并编译 PostgreSQL：

```bash
sudo -u qtt bash -lc '
set -euo pipefail
cd /home/qtt/worksapces/pg
wget https://ftp.postgresql.org/pub/source/v16.4/postgresql-16.4.tar.gz
tar -vxf postgresql-16.4.tar.gz
cd postgresql-16.4
mkdir -p /home/qtt/worksapces/pg/pgBuild
./configure --prefix=/home/qtt/worksapces/pg/pgBuild \
  --enable-debug \
  --enable-depend \
  --enable-cassert \
  CFLAGS="-O2 -g -ggdb -fno-omit-frame-pointer"
make -j"$(nproc)"
make install -j"$(nproc)"
make -C contrib/pg_stat_statements -j"$(nproc)"
make -C contrib/pg_stat_statements install
'
```

初始化数据库：

```bash
sudo -u qtt bash -lc '
set -euo pipefail
cd /home/qtt/worksapces/pg/pgBuild
mkdir -p data
./bin/initdb -D ./data --encoding=UTF8 --locale=C
'
```

修改 `data/postgresql.conf`：

```bash
sudo -u qtt tee -a /home/qtt/worksapces/pg/pgBuild/data/postgresql.conf >/dev/null <<'EOF'
listen_addresses = '*'
port = 5432
timezone = 'Asia/Shanghai'
shared_preload_libraries = 'pg_stat_statements'
pg_stat_statements.track = all
pg_stat_statements.max = 20000
pg_stat_statements.track_utility = on
pg_stat_statements.save = on
EOF
```

修改 `data/pg_hba.conf`，允许宿主机端口转发访问：

```bash
sudo -u qtt tee -a /home/qtt/worksapces/pg/pgBuild/data/pg_hba.conf >/dev/null <<'EOF'
host    all             all             0.0.0.0/0               md5
host    all             all             ::/0                    md5
EOF
```

启动 PostgreSQL：

```bash
cd /home/qtt/worksapces/pg/pgBuild
sudo -u qtt ./bin/pg_ctl -D ./data -l logfile start
```

创建实验数据库、密码与扩展：

```bash
cd /home/qtt/worksapces/pg/pgBuild
sudo -u qtt ./bin/psql -d postgres <<'SQL'
ALTER USER qtt WITH PASSWORD '123456';
CREATE DATABASE lab1 OWNER qtt;
\c lab1
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
SQL
```

常用命令：

```bash
# 启动或重启
cd /home/qtt/worksapces/pg/pgBuild && sudo -u qtt ./bin/pg_ctl -D ./data -l logfile restart

# 登录 lab1
cd /home/qtt/worksapces/pg/pgBuild && sudo -u qtt ./bin/psql -d lab1

# 停止
cd /home/qtt/worksapces/pg/pgBuild && sudo -u qtt ./bin/pg_ctl -D ./data -l logfile stop
```

如果使用仓库脚本默认参数，需要注意脚本默认 `--pg-db lab1 --pg-user postgres --psql-bin psql`。按上面的原始实验用户 `qtt` 部署时，应使用：

```bash
export QEMU_PG_DB=lab1
export QEMU_PG_USER=qtt
export QEMU_PSQL_BIN=/home/qtt/worksapces/pg/pgBuild/bin/psql
```

或在运行脚本时显式传入：

```bash
--pg-db lab1 --pg-user qtt --psql-bin /home/qtt/worksapces/pg/pgBuild/bin/psql
```

## PostgreSQL 参数配置

第三章 QEMU VM 总内存为 32 GB。原始 PostgreSQL 参数按 16 GB 可用数据库内存保守生成，适用于避免 QEMU 与系统页缓存互相挤占；如计划让 PostgreSQL 使用更多内存，可重新用 PGTune 按 32 GB 生成。

在 `lab1` 数据库中执行：

```sql
ALTER SYSTEM SET max_connections = '100';
ALTER SYSTEM SET shared_buffers = '4GB';
ALTER SYSTEM SET effective_cache_size = '12GB';
ALTER SYSTEM SET maintenance_work_mem = '2GB';
ALTER SYSTEM SET checkpoint_completion_target = '0.9';
ALTER SYSTEM SET wal_buffers = '16MB';
ALTER SYSTEM SET default_statistics_target = '500';
ALTER SYSTEM SET random_page_cost = '1.1';
ALTER SYSTEM SET effective_io_concurrency = '200';
ALTER SYSTEM SET work_mem = '19418kB';
ALTER SYSTEM SET huge_pages = 'off';
ALTER SYSTEM SET min_wal_size = '4GB';
ALTER SYSTEM SET max_wal_size = '16GB';
ALTER SYSTEM SET max_worker_processes = '8';
ALTER SYSTEM SET max_parallel_workers_per_gather = '4';
ALTER SYSTEM SET max_parallel_workers = '8';
ALTER SYSTEM SET max_parallel_maintenance_workers = '4';
```

执行后重启 PostgreSQL：

```bash
cd /home/qtt/worksapces/pg/pgBuild
sudo -u qtt ./bin/pg_ctl -D ./data -l logfile restart
```

验证：

```bash
cd /home/qtt/worksapces/pg/pgBuild
sudo -u qtt ./bin/psql -d lab1 -c "SHOW shared_buffers;"
sudo -u qtt ./bin/psql -d lab1 -c "SHOW shared_preload_libraries;"
```

## pgvector 0.8.0 编译安装

以下步骤在三个 VM 内分别执行。

获取源码：

```bash
cd /home/qtt/worksapces/pg
git clone --branch v0.8.0 https://github.com/pgvector/pgvector.git
cd pgvector
export PG_CONFIG=/home/qtt/worksapces/pg/pgBuild/bin/pg_config
```

建议保留调试信息和向量化报告。可修改 `Makefile`：

```makefile
PG_CFLAGS += -ggdb -g -O2
PG_CFLAGS += -fopt-info-vec
```

也可以不改文件，直接在 `make` 时传入 `PG_CFLAGS`。第三章 QEMU 标量/向量化模式的编译口径如下：

| 模式   | 架构           | `PG_CFLAGS`                                                                       | `OPTFLAGS`            |
| ------ | -------------- | ----------------------------------------------------------------------------------- | ----------------------- |
| scalar | x86/ARM/RISC-V | `-O2 -g -fno-tree-vectorize`                                                      | 空                      |
| vector | x86            | `-O2 -g -ftree-vectorize -fassociative-math -fno-signed-zeros -fno-trapping-math` | `-mavx2`              |
| vector | ARM            | 同上                                                                                | `-march=armv8-a+simd` |
| vector | RISC-V         | 同上                                                                                | `-march=rv64gcv`      |

x86/ARM 普通安装可使用：

```bash
make clean || true
make PG_CONFIG="$PG_CONFIG" \
  PG_CFLAGS="-O2 -g -ggdb -ftree-vectorize -fassociative-math -fno-signed-zeros -fno-trapping-math" \
  OPTFLAGS="-march=native" \
  -j"$(nproc)"
sudo make PG_CONFIG="$PG_CONFIG" install -j"$(nproc)"
```

第三章统一仿真线里的 x86/ARM/RISC-V 对比，最终仍以各自对应的 `OPTFLAGS` 为准；普通安装仅用于基础环境，向量化对比时再切换到表格中的向量参数。

RISC-V RVV 安装可使用：

```bash
make clean || true
make PG_CONFIG="$PG_CONFIG" \
  PG_CFLAGS="-O2 -g -ggdb -ftree-vectorize -fassociative-math -fno-signed-zeros -fno-trapping-math" \
  OPTFLAGS="-march=rv64gcv" \
  -j"$(nproc)"
sudo make PG_CONFIG="$PG_CONFIG" install -j"$(nproc)"
```

如需使用更完整的 RISC-V 架构字符串，可将 `OPTFLAGS` 设置为：

```bash
OPTFLAGS="-march=rv64imafdcv_zicbom_zicboz_zicntr_zicond_zicsr_zifencei_zihintntl_zihintpause_zihpm_zfh_zfhmin_zca_zcd_zba_zbb_zbc_zbs_zkt_zve32f_zve32x_zve64d_zve64f_zve64x_zvfh"
```

安装后在 `lab1` 数据库启用扩展：

```bash
cd /home/qtt/worksapces/pg/pgBuild
sudo -u qtt ./bin/psql -d lab1 <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extversion FROM pg_extension WHERE extname = 'vector';
SQL
```

确认 `vector.control` 已安装：

```bash
ls /home/qtt/worksapces/pg/pgBuild/share/postgresql/extension/vector.control
```

仓库脚本 `run_qemu_index_builds.py --prepare-pgvector` 会按 scalar/vector 模式自动复制并重编 pgvector。若使用该模式，保证 VM 内已有 PostgreSQL/GCC，并传入正确的 `PG_CONFIG`：

```bash
python3 run_qemu_index_builds.py \
  --local \
  --arch all \
  --datasets all \
  --index-types hnsw,ivfflat \
  --modes scalar,vector \
  --runs 5 \
  --prepare-pgvector \
  --pgvector-host-path "$HOME/riscv/lab1/pgvector" \
  --pg-config /home/qtt/worksapces/pg/pgBuild/bin/pg_config \
  --pg-db lab1 \
  --pg-user qtt \
  --psql-bin /home/qtt/worksapces/pg/pgBuild/bin/psql
```

## 数据集导入

第三章 QEMU 线使用 ANN-Benchmarks 数据集，表名与参数由 `lab1/QEMU测试/qemu_sql_templates.py` 定义：

| 数据集  | HDF5 文件                      | 表名                      | 维度 | 训练向量数 | IVF_FLAT lists |
| ------- | ------------------------------ | ------------------------- | ---- | ---------- | -------------- |
| NYTimes | `nytimes-256-angular.hdf5`   | `nytimes_256_angular`   | 256  | 290000     | 538            |
| SIFT1M  | `sift-128-euclidean.hdf5`    | `sift_128_euclidean`    | 128  | 1000000    | 1000           |
| GloVe1M | `glove-200-angular.hdf5`     | `glove_200_angular`     | 200  | 1180000    | 1000           |
| DEEP1M  | `deep-image-96-angular.hdf5` | `deep_image_96_angular` | 96   | 1000000    | 1000           |
| GIST1M  | `gist-960-euclidean.hdf5`    | `gist_960_euclidean`    | 960  | 300000     | 548            |

在运行导入脚本的机器上安装 Python 依赖：

```bash
python3 -m pip install h5py psycopg2-binary
```

如果在 VM 内导入，连接本机 `5432`：

```bash
cd /path/to/lab1/QEMU测试
export PGPASSWORD=123456
python3 import_qemu_datasets.py \
  --data-dir data \
  --datasets all \
  --host 127.0.0.1 \
  --port 5432 \
  --dbname lab1 \
  --user qtt \
  --drop-existing \
  --analyze
```

如果在 QEMU 宿主机通过端口转发分别导入三台 VM：

```bash
cd "$HOME/riscv/lab1/QEMU测试"
export PGPASSWORD=123456

python3 import_qemu_datasets.py --data-dir data --datasets all --host 127.0.0.1 --port 51001 --dbname lab1 --user qtt --drop-existing --analyze
python3 import_qemu_datasets.py --data-dir data --datasets all --host 127.0.0.1 --port 51002 --dbname lab1 --user qtt --drop-existing --analyze
python3 import_qemu_datasets.py --data-dir data --datasets all --host 127.0.0.1 --port 51003 --dbname lab1 --user qtt --drop-existing --analyze
```

验证单表行数和维度：

```bash
cd /home/qtt/worksapces/pg/pgBuild
sudo -u qtt ./bin/psql -d lab1 <<'SQL'
SELECT count(*), vector_dims(value) FROM sift_128_euclidean GROUP BY vector_dims(value);
SQL
```

## perf 与调试符号

第三章 QEMU 线有两类 perf：

- VM 内 perf：用于检查 PostgreSQL/pgvector 或测试程序的函数与指令热点。
- 宿主机 perf：用于采样 `qemu-system-riscv64`，分析 QEMU RVV 访存路径。第三章 3.4 的 RISC-V QEMU 归因主要使用宿主机侧 perf。

在三个 VM 内安装 perf 与 libc 调试符号：

```bash
sudo apt update
sudo apt install -y linux-tools-common linux-tools-$(uname -r) libc6-dbg
perf --version
```

启用 Ubuntu 22.04 ddebs 仓库：

```bash
sudo tee -a /etc/apt/sources.list >/dev/null <<'EOF'
deb http://ddebs.ubuntu.com jammy main restricted universe multiverse
deb http://ddebs.ubuntu.com jammy-updates main restricted universe multiverse
deb http://ddebs.ubuntu.com jammy-proposed main restricted universe multiverse
EOF
sudo apt install -y ubuntu-dbgsym-keyring
sudo apt update
```

安装当前内核调试符号：

```bash
uname -r
apt-cache search linux-image-$(uname -r)-dbgsym
sudo apt install -y linux-image-$(uname -r)-dbgsym
ls /usr/lib/debug/boot/
```

采样验证：

```bash
sudo perf record -a -g -- sleep 10
sudo perf report
```

查看指定函数：

```bash
sudo perf annotate --stdio --symbol="vector_l2_squared_distance"
```

宿主机侧 RISC-V QEMU perf 归因：

```bash
cd "$HOME/riscv/lab1/QEMU测试"
python3 run_qemu_perf_analysis.py \
  --local \
  --duration 60 \
  --output-dir results_qemu_full_<timestamp>/perf
```

## 向量化验证样例

可在三个 VM 内用一个简单程序验证 GCC 14.1 和向量化编译链路。

创建 `vector_test.c`：

```c
#include <stdio.h>
#include <stdlib.h>

#define N 100000000

__attribute__((noinline)) void vector_add(float *a, float *b, float *c, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    float *a = (float *)malloc(N * sizeof(float));
    float *b = (float *)malloc(N * sizeof(float));
    float *c = (float *)malloc(N * sizeof(float));
    if (a == NULL || b == NULL || c == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }
    for (int i = 0; i < N; i++) {
        a[i] = i;
        b[i] = i * 2;
    }
    vector_add(a, b, c, N);
    printf("c[0] = %f, c[%d] = %f\n", c[0], N - 1, c[N - 1]);
    free(a);
    free(b);
    free(c);
    return 0;
}
```

编译：

```bash
# x86
gcc -O3 -ftree-vectorize -fopt-info-vec-all -mavx2 -o vector_test vector_test.c

# ARM
gcc -O3 -ftree-vectorize -fopt-info-vec-all -march=armv8-a+simd -o vector_test vector_test.c

# RISC-V
gcc -O3 -ftree-vectorize -fopt-info-vec-all -march=rv64gcv -o vector_test vector_test.c
```

采样：

```bash
sudo perf record -g -F 1999 ./vector_test
sudo perf annotate --stdio --symbol="vector_add"
```

## 复现实验前检查

在 QEMU 宿主机检查三台 VM：

```bash
cd "$HOME/riscv/lab1/QEMU测试"
./run_vm.sh status --arch all
./run_vm.sh start --arch all
```

检查 VM 内 PostgreSQL、pgvector 和 GCC：

```bash
ssh -p 51011 ubuntu@localhost 'gcc --version | head -n 1'
ssh -p 51012 ubuntu@localhost 'gcc --version | head -n 1'
ssh -p 51013 ubuntu@localhost 'gcc --version | head -n 1'

ssh -p 51011 ubuntu@localhost 'cd /home/qtt/worksapces/pg/pgBuild && sudo -u qtt ./bin/psql -d lab1 -At -c "SELECT extversion FROM pg_extension WHERE extname = '\''vector'\'';"'
ssh -p 51012 ubuntu@localhost 'cd /home/qtt/worksapces/pg/pgBuild && sudo -u qtt ./bin/psql -d lab1 -At -c "SELECT extversion FROM pg_extension WHERE extname = '\''vector'\'';"'
ssh -p 51013 ubuntu@localhost 'cd /home/qtt/worksapces/pg/pgBuild && sudo -u qtt ./bin/psql -d lab1 -At -c "SELECT extversion FROM pg_extension WHERE extname = '\''vector'\'';"'
```

运行最小 smoke：

```bash
cd "$HOME/riscv/lab1/QEMU测试"
python3 run_qemu_index_builds.py \
  --local \
  --smoke \
  --arch all \
  --runs 1 \
  --pg-db lab1 \
  --pg-user qtt \
  --psql-bin /home/qtt/worksapces/pg/pgBuild/bin/psql
```

正式运行前确认：

- x86/ARM/RISC-V VM 均能通过 `51011/51012/51013` SSH 登录。
- VM 内 PostgreSQL 监听 guest `5432`，宿主机端口分别为 `51001/51002/51003`。
- 数据库 `lab1` 已创建，`CREATE EXTENSION IF NOT EXISTS vector;` 可执行。
- GCC 版本为 14.1.0。
- pgvector 版本为 0.8.0。
- scalar/vector 模式对应不同 pgvector 编译口径，不能只改 CSV 标签。
- normal 构建耗时与 perf 采样分开执行；perf 结果只用于归因分析。

## 结果脚本

运行完成后可用以下脚本聚合与绘图：

| 脚本                                      | 用途                                                                              |
| ----------------------------------------- | --------------------------------------------------------------------------------- |
| `aggregate_qemu_results.py`             | 从 `results_all.csv` 和 perf report 生成表 3-6、图 3-1、表 3-7、图 3-2 所需 CSV |
| `qemu_speedup_draw.py`                  | 根据 `图3-1_索引向量化加速比.csv` 生成 `索引向量化加速比_组合.png`            |
| `qemu_phase_draw.py`                    | 根据 `各ISA执行阶段耗时占比.csv` 生成 `各ISA执行阶段耗时占比.png`             |
| `generate_all_figures.py`               | 统一生成图 3-1 和图 3-2                                                           |
| `解析性能数据.py` / `计算类别占比.py` | 历史解析脚本，保留作人工核对参考                                                  |

聚合与绘图：

```bash
python3 aggregate_qemu_results.py \
  --input results_qemu_full_<timestamp> \
  --output-dir results_qemu_full_<timestamp>

python3 generate_all_figures.py \
  --input-dir results_qemu_full_<timestamp>
```

期望生成：

```text
results_qemu_full_<timestamp>/图3-1_索引向量化加速比.csv
results_qemu_full_<timestamp>/各ISA执行阶段耗时占比.csv
results_qemu_full_<timestamp>/png/索引向量化加速比_组合.png
results_qemu_full_<timestamp>/png/各ISA执行阶段耗时占比.png
```

## QEMU 源码参考

当前仓库中的 `qemu/` 子目录只保存 QEMU 关键源码片段，便于说明 RISC-V RVV 路径和 TCG 访存路径：

| 文件                                             | 用途                       |
| ------------------------------------------------ | -------------------------- |
| `qemu/accel/tcg/cputlb.c`                      | TCG 地址转换和访存路径参考 |
| `qemu/target/riscv/vector_helper.c`            | RISC-V 向量 helper 参考    |
| `qemu/target/riscv/insn_trans/trans_rvv.c.inc` | RVV 指令翻译参考           |

## 环境配置截图证明

本节用于保存 QEMU 环境配置完成后的终端证明截图。以下命令在本地 Windows PowerShell 中执行，通过 SSH 登录 `L20x1` 宿主机检查 QEMU、三台 VM、端口映射，以及各 VM 内 GCC、PostgreSQL、pgvector 软件栈。

### 1. 宿主机与 QEMU 版本

```powershell
ssh L20x1 @'
export QEMU_BASE="$HOME/riscv"
export QEMU_ROOT="$QEMU_BASE/qemu-9.0.2"
export LD_LIBRARY_PATH="$QEMU_BASE/host-deps/root/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"

echo "===== Host / QEMU ====="
hostname
uname -a
"$QEMU_ROOT/build/qemu-system-x86_64" --version | head -n 1
"$QEMU_ROOT/build/qemu-system-aarch64" --version | head -n 1
"$QEMU_ROOT/build/qemu-system-riscv64" --version | head -n 1
'@
```

截图位置：

![1778944921207](image/QEMU环境配置/1778944921207.png)

### 2. 三台 VM 运行状态

```powershell
ssh L20x1 @'
echo "===== QEMU VM Processes ====="
pgrep -af "qemu-system-(x86_64|aarch64|riscv64)" || true
'@
```

截图位置：

![1778944958235](image/QEMU环境配置/1778944958235.png)

### 3. SSH 与 PostgreSQL 端口映射

```powershell
ssh L20x1 @'
echo "===== Forwarded Ports ====="
ss -lntp | grep -E ":(51001|51002|51003|51011|51012|51013)\b" || true
'@
```

截图位置：

![1778944976322](image/QEMU环境配置/1778944976322.png)

### 4. VM 软件栈示例-x86

```powershell
ssh L20x1 @'
ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 51011 ubuntu@localhost 'bash -s' <<'EOF'
echo "===== x86 guest ====="
echo "machine=$(uname -m)"
if [ -x /usr/local/gcc-14/bin/gcc ]; then
  /usr/local/gcc-14/bin/gcc --version | head -n 1
else
  gcc --version | head -n 1
fi
sudo -u qtt bash -lc 'cd /home/qtt/worksapces/pg/pgBuild && ./bin/postgres --version'
echo -n "pgvector="
sudo -u qtt bash -lc 'cd /home/qtt/worksapces/pg/pgBuild && ./bin/psql -d lab1 -At -c "SELECT extversion FROM pg_extension WHERE extname = '\''vector'\'';"'
EOF
'@
```

截图位置：

![1778945002600](image/QEMU环境配置/1778945002600.png)
