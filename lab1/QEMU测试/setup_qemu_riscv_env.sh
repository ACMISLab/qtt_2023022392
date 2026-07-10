#!/usr/bin/env bash
set -euo pipefail

# Prepare the Chapter 3 QEMU host layout under $HOME/riscv by default.
# This script is intended to run on the remote QEMU host, for example L20x1.

REMOTE_ROOT="${RISCV_ROOT:-${HOME}/riscv}"
QEMU_VERSION="${QEMU_VERSION:-9.0.2}"
QEMU_ROOT=""
QEMU_SOURCE=""
PUBLIC_KEY_FILE="${HOME}/.ssh/id_rsa.pub"
IMAGE_SIZE="150G"
RV_DISK_SIZE="256G"
INSTALL_DEPS=0
BUILD_QEMU=0
DOWNLOAD_IMAGES=0
GENERATE_CLOUD_INIT=0
FORCE=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: setup_qemu_riscv_env.sh [options]

Prepare the QEMU host layout used by lab1 Chapter 3 experiments.

Default layout:
  $HOME/riscv/qemu-9.0.2/build/qemu-system-x86_64
  $HOME/riscv/qemu-9.0.2/build/qemu-system-aarch64
  $HOME/riscv/qemu-9.0.2/build/qemu-system-riscv64
  $HOME/riscv/x86-qemu
  $HOME/riscv/arm-qemu
  $HOME/riscv/rv-qemu

Options:
  --root PATH              Host root directory, default: $HOME/riscv
  --qemu-root PATH         QEMU source/build directory, default: ROOT/qemu-9.0.2
  --qemu-source PATH       Existing QEMU source directory to link as qemu-9.0.2
  --qemu-version VERSION   QEMU directory suffix, default: 9.0.2
  --install-deps           Install host dependencies with apt
  --build-qemu             Configure and build QEMU system-mode binaries
  --download-images        Download Ubuntu images and firmware if missing
  --generate-cloud-init    Generate cloud-init user-data.img for x86/ARM
  --public-key-file PATH   Public key for cloud-init, default: ~/.ssh/id_rsa.pub
  --image-size SIZE        x86/ARM cloud image size, default: 150G
  --rv-disk-size SIZE      RISC-V raw disk size, default: 256G
  --force                  Overwrite generated start.sh files
  --dry-run                Print actions without changing files
  -h, --help               Show this help
EOF
}

log() {
  printf '[setup-qemu] %s\n' "$*"
}

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [ "$DRY_RUN" -eq 0 ]; then
    "$@"
  fi
}

write_file() {
  local path="$1"
  shift
  if [ -e "$path" ] && [ "$FORCE" -eq 0 ]; then
    log "Keep existing file: $path"
    return 0
  fi
  log "Write $path"
  if [ "$DRY_RUN" -eq 0 ]; then
    mkdir -p "$(dirname "$path")"
    cat > "$path"
    chmod +x "$path"
  else
    cat >/dev/null
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --root)
      REMOTE_ROOT="$2"
      shift 2
      ;;
    --qemu-root)
      QEMU_ROOT="$2"
      shift 2
      ;;
    --qemu-source)
      QEMU_SOURCE="$2"
      shift 2
      ;;
    --qemu-version)
      QEMU_VERSION="$2"
      shift 2
      ;;
    --install-deps)
      INSTALL_DEPS=1
      shift
      ;;
    --build-qemu)
      BUILD_QEMU=1
      shift
      ;;
    --download-images)
      DOWNLOAD_IMAGES=1
      shift
      ;;
    --generate-cloud-init)
      GENERATE_CLOUD_INIT=1
      shift
      ;;
    --public-key-file)
      PUBLIC_KEY_FILE="$2"
      shift 2
      ;;
    --image-size)
      IMAGE_SIZE="$2"
      shift 2
      ;;
    --rv-disk-size)
      RV_DISK_SIZE="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ -z "$QEMU_ROOT" ]; then
  QEMU_ROOT="${REMOTE_ROOT}/qemu-${QEMU_VERSION}"
fi

X86_DIR="${REMOTE_ROOT}/x86-qemu"
ARM_DIR="${REMOTE_ROOT}/arm-qemu"
RV_DIR="${REMOTE_ROOT}/rv-qemu"

log "Remote root: $REMOTE_ROOT"
log "QEMU root:   $QEMU_ROOT"

run mkdir -p "$REMOTE_ROOT" "$X86_DIR" "$ARM_DIR" "$RV_DIR"

if [ "$INSTALL_DEPS" -eq 1 ]; then
  run sudo apt update
  run sudo apt install -y \
    cloud-image-utils vim-gtk opensbi qemu-system-misc u-boot-qemu \
    gzip qemu-efi qemu-system-x86 wget ca-certificates \
    ninja-build meson pkg-config libglib2.0-dev libpixman-1-dev
fi

if [ ! -e "$QEMU_ROOT" ]; then
  if [ -n "$QEMU_SOURCE" ] && [ -d "$QEMU_SOURCE" ]; then
    run ln -s "$QEMU_SOURCE" "$QEMU_ROOT"
  elif [ -d "${REMOTE_ROOT}/src/qemu-${QEMU_VERSION}" ]; then
    run ln -s "${REMOTE_ROOT}/src/qemu-${QEMU_VERSION}" "$QEMU_ROOT"
  elif [ -d "${REMOTE_ROOT}/src/qemu-9.2.0" ]; then
    log "Found ${REMOTE_ROOT}/src/qemu-9.2.0; link it as qemu-${QEMU_VERSION} for path compatibility."
    run ln -s "${REMOTE_ROOT}/src/qemu-9.2.0" "$QEMU_ROOT"
  else
    log "QEMU source not found. Place qemu-${QEMU_VERSION} at $QEMU_ROOT or pass --qemu-source."
    run mkdir -p "$QEMU_ROOT"
  fi
fi

if [ "$BUILD_QEMU" -eq 1 ]; then
  if [ ! -x "${QEMU_ROOT}/configure" ]; then
    echo "QEMU configure script not found: ${QEMU_ROOT}/configure" >&2
    exit 3
  fi
  run bash -lc "cd $(printf '%q' "$QEMU_ROOT") && ./configure --target-list=x86_64-softmmu,aarch64-softmmu,riscv64-softmmu"
  run bash -lc "cd $(printf '%q' "$QEMU_ROOT") && make -j\"\$(nproc)\""
fi

write_file "${X86_DIR}/start.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
QEMU_ROOT="\${QEMU_ROOT:-${QEMU_ROOT}}"
QEMU_BIN="\${QEMU_ROOT}/build/qemu-system-x86_64"
LOG_FILE="\${LOG_FILE:-qemu_x86.log}"
MEMORY="\${MEMORY:-32G}"
SMP="\${SMP:-8,sockets=1,cores=8,threads=1}"
USER_DATA_ARGS=()
if [ -f user-data.img ]; then
  USER_DATA_ARGS=(-drive file=user-data.img,format=raw,if=virtio)
fi
nohup "\${QEMU_BIN}" \\
  -L "\${QEMU_ROOT}/pc-bios" \\
  -cpu "\${CPU:-max,avx512=on}" \\
  -m "\${MEMORY}" \\
  -smp "\${SMP}" \\
  -nographic \\
  -drive file=jammy-server-cloudimg-amd64.img,format=qcow2,if=virtio \\
  "\${USER_DATA_ARGS[@]}" \\
  -netdev user,id=net0,hostfwd=tcp::51001-:5432,hostfwd=tcp::51011-:22 \\
  -device virtio-net-pci,netdev=net0 > "\${LOG_FILE}" 2>&1 &
echo \$! > x86.pid
echo "QEMU x86 started, pid=\$(cat x86.pid), log=\${LOG_FILE}"
EOF

write_file "${ARM_DIR}/start.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
QEMU_ROOT="\${QEMU_ROOT:-${QEMU_ROOT}}"
QEMU_BIN="\${QEMU_ROOT}/build/qemu-system-aarch64"
LOG_FILE="\${LOG_FILE:-qemu_aarch64.log}"
MEMORY="\${MEMORY:-32G}"
SMP="\${SMP:-8,sockets=1,cores=8,threads=1}"
USER_DATA_ARGS=()
if [ -f user-data.img ]; then
  USER_DATA_ARGS=(-drive file=user-data.img,format=raw,if=virtio)
fi
nohup "\${QEMU_BIN}" \\
  -machine virt \\
  -cpu "\${CPU:-cortex-a72}" \\
  -m "\${MEMORY}" \\
  -smp "\${SMP}" \\
  -nographic \\
  -bios QEMU_EFI.fd \\
  -drive file=jammy-server-cloudimg-arm64.img,format=qcow2,if=virtio \\
  "\${USER_DATA_ARGS[@]}" \\
  -netdev user,id=net0,hostfwd=tcp::51002-:5432,hostfwd=tcp::51012-:22 \\
  -device virtio-net-device,netdev=net0 > "\${LOG_FILE}" 2>&1 &
echo \$! > arm.pid
echo "QEMU AArch64 started, pid=\$(cat arm.pid), log=\${LOG_FILE}"
EOF

write_file "${RV_DIR}/start.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
QEMU_ROOT="\${QEMU_ROOT:-${QEMU_ROOT}}"
QEMU_BIN="\${QEMU_ROOT}/build/qemu-system-riscv64"
LOG_FILE="\${LOG_FILE:-qemu_riscv64.log}"
MEMORY="\${MEMORY:-32G}"
SMP="\${SMP:-8,sockets=1,cores=8,threads=1}"
nohup "\${QEMU_BIN}" \\
  -L "\${QEMU_ROOT}/pc-bios" \\
  -machine virt \\
  -cpu "\${CPU:-rv64,v=true,sscofpmf=true}" \\
  -m "\${MEMORY}" \\
  -smp "\${SMP}" \\
  -nographic \\
  -bios /usr/lib/riscv64-linux-gnu/opensbi/generic/fw_jump.bin \\
  -kernel /usr/lib/u-boot/qemu-riscv64_smode/u-boot.bin \\
  -netdev user,id=net0,hostfwd=tcp::51003-:5432,hostfwd=tcp::51013-:22 \\
  -device virtio-net-device,netdev=net0 \\
  -drive file=disk,format=raw,if=virtio \\
  -device virtio-rng-pci > "\${LOG_FILE}" 2>&1 &
echo \$! > rv.pid
echo "QEMU RISC-V started, pid=\$(cat rv.pid), log=\${LOG_FILE}"
EOF

if [ "$GENERATE_CLOUD_INIT" -eq 1 ]; then
  if [ ! -f "$PUBLIC_KEY_FILE" ]; then
    echo "Public key file not found: $PUBLIC_KEY_FILE" >&2
    exit 4
  fi
  if ! command -v cloud-localds >/dev/null 2>&1; then
    echo "cloud-localds not found. Run with --install-deps first." >&2
    exit 5
  fi
  KEY_CONTENT="$(tr -d '\r\n' < "$PUBLIC_KEY_FILE")"
  for dir in "$X86_DIR" "$ARM_DIR"; do
    run mkdir -p "$dir"
    if [ "$DRY_RUN" -eq 0 ]; then
      cat > "${dir}/user-data" <<EOF
#cloud-config
users:
  - name: ubuntu
    ssh_authorized_keys:
      - ${KEY_CONTENT}
    sudo: ['ALL=(ALL) NOPASSWD:ALL']
    groups: sudo
    shell: /bin/bash
  - name: root
    ssh_authorized_keys:
      - ${KEY_CONTENT}
    shell: /bin/bash
ssh_pwauth: false
disable_root: false
EOF
    fi
    run cloud-localds "${dir}/user-data.img" "${dir}/user-data"
  done
fi

if [ "$DOWNLOAD_IMAGES" -eq 1 ]; then
  run bash -lc "cd $(printf '%q' "$X86_DIR") && [ -f jammy-server-cloudimg-amd64.img ] || wget https://cloud-images.ubuntu.com/jammy/current/jammy-server-cloudimg-amd64.img"
  run bash -lc "cd $(printf '%q' "$ARM_DIR") && [ -f jammy-server-cloudimg-arm64.img ] || wget https://cloud-images.ubuntu.com/jammy/current/jammy-server-cloudimg-arm64.img"
  run bash -lc "cd $(printf '%q' "$ARM_DIR") && [ -f QEMU_EFI.fd ] || wget https://releases.linaro.org/components/kernel/uefi-linaro/latest/release/qemu64/QEMU_EFI.fd"
  run bash -lc "cd $(printf '%q' "$RV_DIR") && { [ -f ubuntu-22.04.5-live-server-riscv64.img ] || { [ -f ubuntu-22.04.5-live-server-riscv64.img.gz ] || wget https://cdimage.ubuntu.com/releases/22.04/release/ubuntu-22.04.5-live-server-riscv64.img.gz; gzip -dk ubuntu-22.04.5-live-server-riscv64.img.gz; }; }"
  if [ -x "${QEMU_ROOT}/build/qemu-img" ]; then
    if [ -f "${X86_DIR}/jammy-server-cloudimg-amd64.img" ]; then
      run "${QEMU_ROOT}/build/qemu-img" resize "${X86_DIR}/jammy-server-cloudimg-amd64.img" "$IMAGE_SIZE"
    fi
    if [ -f "${ARM_DIR}/jammy-server-cloudimg-arm64.img" ]; then
      run "${QEMU_ROOT}/build/qemu-img" resize "${ARM_DIR}/jammy-server-cloudimg-arm64.img" "$IMAGE_SIZE"
    fi
    if [ ! -f "${RV_DIR}/disk" ]; then
      run "${QEMU_ROOT}/build/qemu-img" create -f raw "${RV_DIR}/disk" "$RV_DISK_SIZE"
    else
      log "Keep existing RISC-V disk: ${RV_DIR}/disk"
    fi
  else
    log "qemu-img is missing; skip image resize/disk creation."
  fi
fi

missing=0
for file in \
  "${QEMU_ROOT}/build/qemu-system-x86_64" \
  "${QEMU_ROOT}/build/qemu-system-aarch64" \
  "${QEMU_ROOT}/build/qemu-system-riscv64"; do
  if [ ! -x "$file" ]; then
    echo "MISSING_QEMU_BIN $file" >&2
    missing=1
  fi
done

for dir in "$X86_DIR" "$ARM_DIR" "$RV_DIR"; do
  if [ ! -d "$dir" ]; then
    echo "MISSING_VM_DIR $dir" >&2
    missing=1
  fi
done

cat <<EOF

QEMU host layout summary:
  base dir:  ${REMOTE_ROOT}
  qemu root: ${QEMU_ROOT}
  x86 VM:    ${X86_DIR}
  ARM VM:    ${ARM_DIR}
  RISC-V VM: ${RV_DIR}

Smoke command from local Windows:
  pwsh -NoProfile -ExecutionPolicy Bypass -File lab1/QEMU测试/smoke_l20x1.ps1 -QemuBase ${REMOTE_ROOT} -QemuRoot ${QEMU_ROOT} -RemoteBase ${REMOTE_ROOT}/lab1

Smoke command from local shell:
  SSH_HOST=L20x1 RISCV_ROOT=${REMOTE_ROOT} REMOTE_BASE=${REMOTE_ROOT}/lab1 BASE_DIR=${REMOTE_ROOT} QEMU_ROOT=${QEMU_ROOT} bash lab1/QEMU测试/smoke_l20x1.sh
EOF

if [ "$missing" -ne 0 ]; then
  echo "Layout directories are ready, but QEMU system-mode binaries are missing." >&2
  echo "Run again with --build-qemu after placing QEMU source under ${QEMU_ROOT}, or pass --qemu-source." >&2
  exit 6
fi

log "Done."
