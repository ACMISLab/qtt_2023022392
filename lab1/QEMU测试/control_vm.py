#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Control helper for the Chapter 3 QEMU VMs.

The script intentionally keeps secrets out of the repository. Cloud-init user
data is generated from a public key file, and VM passwords are never stored.
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


DEFAULT_BASE_DIR = Path(os.environ.get("RISCV_ROOT", str(Path.home() / "riscv")))
DEFAULT_QEMU_ROOT = DEFAULT_BASE_DIR / "qemu-9.0.2"
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "id_rsa.pub"


@dataclass(frozen=True)
class VMConfig:
    name: str
    workdir: str
    qemu_bin: str
    ssh_port: int
    pg_port: int
    image: Optional[str]
    log_file: str
    args: List[str]


def qemu_build(root: Path, binary: str) -> str:
    return str(root / "build" / binary)


def configs(base_dir: Path, qemu_root: Path) -> dict[str, VMConfig]:
    pc_bios = str(qemu_root / "pc-bios")

    return {
        "x86": VMConfig(
            name="x86",
            workdir=str(base_dir / "x86-qemu"),
            qemu_bin=qemu_build(qemu_root, "qemu-system-x86_64"),
            ssh_port=51011,
            pg_port=51001,
            image="jammy-server-cloudimg-amd64.img",
            log_file="qemu_x86.log",
            args=[
                "-L",
                pc_bios,
                "-cpu",
                "max,avx512=on",
                "-m",
                "32G",
                "-smp",
                "8,sockets=1,cores=8,threads=1",
                "-nographic",
                "-drive",
                "file=jammy-server-cloudimg-amd64.img,format=qcow2,if=virtio",
                "-drive",
                "file=user-data.img,format=raw,if=virtio",
                "-netdev",
                "user,id=net0,hostfwd=tcp::51001-:5432,hostfwd=tcp::51011-:22",
                "-device",
                "virtio-net-pci,netdev=net0",
            ],
        ),
        "arm": VMConfig(
            name="arm",
            workdir=str(base_dir / "arm-qemu"),
            qemu_bin=qemu_build(qemu_root, "qemu-system-aarch64"),
            ssh_port=51012,
            pg_port=51002,
            image="jammy-server-cloudimg-arm64.img",
            log_file="qemu_aarch64.log",
            args=[
                "-machine",
                "virt",
                "-cpu",
                "cortex-a72",
                "-m",
                "32G",
                "-smp",
                "8,sockets=1,cores=8,threads=1",
                "-nographic",
                "-bios",
                "QEMU_EFI.fd",
                "-drive",
                "file=jammy-server-cloudimg-arm64.img,format=qcow2,if=virtio",
                "-drive",
                "file=user-data.img,format=raw,if=virtio",
                "-netdev",
                "user,id=net0,hostfwd=tcp::51002-:5432,hostfwd=tcp::51012-:22",
                "-device",
                "virtio-net-device,netdev=net0",
            ],
        ),
        "rv": VMConfig(
            name="rv",
            workdir=str(base_dir / "rv-qemu"),
            qemu_bin=qemu_build(qemu_root, "qemu-system-riscv64"),
            ssh_port=51013,
            pg_port=51003,
            image="disk",
            log_file="qemu_riscv64.log",
            args=[
                "-L",
                pc_bios,
                "-machine",
                "virt",
                "-cpu",
                "rv64,v=true,sscofpmf=true",
                "-m",
                "32G",
                "-smp",
                "8,sockets=1,cores=8,threads=1",
                "-nographic",
                "-bios",
                "/usr/lib/riscv64-linux-gnu/opensbi/generic/fw_jump.bin",
                "-kernel",
                "/usr/lib/u-boot/qemu-riscv64_smode/u-boot.bin",
                "-netdev",
                "user,id=net0,hostfwd=tcp::51003-:5432,hostfwd=tcp::51013-:22",
                "-device",
                "virtio-net-device,netdev=net0",
                "-drive",
                "file=disk,format=raw,if=virtio",
                "-device",
                "virtio-rng-pci",
            ],
        ),
    }


def quote_cmd(parts: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def run(cmd: List[str], cwd: Optional[Path] = None, dry_run: bool = False) -> int:
    print(quote_cmd(cmd))
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(cwd) if cwd else None)


def vm_pid_file(vm: VMConfig) -> Path:
    return Path(vm.workdir) / f"{vm.name}.pid"


def require_vm_files(vm: VMConfig) -> None:
    missing = []
    if not Path(vm.qemu_bin).exists():
        missing.append(vm.qemu_bin)
    if vm.image and not (Path(vm.workdir) / vm.image).exists():
        missing.append(str(Path(vm.workdir) / vm.image))
    if vm.name in {"x86", "arm"} and not (Path(vm.workdir) / "user-data.img").exists():
        missing.append(str(Path(vm.workdir) / "user-data.img"))
    if vm.name == "arm" and not (Path(vm.workdir) / "QEMU_EFI.fd").exists():
        missing.append(str(Path(vm.workdir) / "QEMU_EFI.fd"))
    if missing:
        raise FileNotFoundError("Missing required file(s):\n" + "\n".join(missing))


def start_vm(vm: VMConfig, dry_run: bool = False) -> None:
    workdir = Path(vm.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    require_vm_files(vm)

    pid_file = vm_pid_file(vm)
    if pid_file.exists():
        pid = pid_file.read_text(encoding="utf-8").strip()
        if pid and process_exists(int(pid)):
            print(f"{vm.name} already appears to be running, pid={pid}")
            return

    log_path = workdir / vm.log_file
    cmd = [vm.qemu_bin] + vm.args
    print(f"Starting {vm.name}; log: {log_path}")
    print(quote_cmd(cmd))
    if dry_run:
        return

    log = log_path.open("ab")
    proc = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    print(f"{vm.name} started, pid={proc.pid}")
    print(f"SSH: ssh -p {vm.ssh_port} ubuntu@localhost")
    print(f"PostgreSQL host port: {vm.pg_port} -> guest 5432")


def process_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_vm(vm: VMConfig, force: bool = False, dry_run: bool = False) -> None:
    pid_file = vm_pid_file(vm)
    if not pid_file.exists():
        print(f"No pid file for {vm.name}: {pid_file}")
        return
    pid_text = pid_file.read_text(encoding="utf-8").strip()
    if not pid_text:
        print(f"Empty pid file for {vm.name}: {pid_file}")
        return
    pid = int(pid_text)
    sig = signal.SIGKILL if force else signal.SIGTERM
    print(f"Stopping {vm.name}, pid={pid}, signal={sig.name}")
    if dry_run:
        return
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        print(f"Process {pid} is not running")
    pid_file.unlink(missing_ok=True)


def status_vm(vm: VMConfig) -> None:
    pid_file = vm_pid_file(vm)
    if not pid_file.exists():
        print(f"{vm.name}: stopped (no pid file)")
        return
    pid_text = pid_file.read_text(encoding="utf-8").strip()
    running = pid_text.isdigit() and process_exists(int(pid_text))
    state = "running" if running else "stale pid file"
    print(f"{vm.name}: {state}, pid={pid_text}, ssh_port={vm.ssh_port}, pg_port={vm.pg_port}")


def ssh_command(vm: VMConfig, user: str = "ubuntu") -> str:
    return f"ssh -p {vm.ssh_port} {user}@localhost"


def generate_cloud_init(path: Path, public_key: Path, user: str = "ubuntu") -> None:
    key = public_key.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"Empty public key file: {public_key}")
    content = f"""#cloud-config
users:
  - name: {user}
    ssh_authorized_keys:
      - {key}
    sudo: ['ALL=(ALL) NOPASSWD:ALL']
    groups: sudo
    shell: /bin/bash
  - name: root
    ssh_authorized_keys:
      - {key}
    shell: /bin/bash
ssh_pwauth: false
disable_root: false
"""
    path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote cloud-init user-data: {path}")


def create_cloud_image(user_data: Path, image: Path, dry_run: bool = False) -> int:
    return run(["cloud-localds", str(image), str(user_data)], dry_run=dry_run)


def resize_image(vm: VMConfig, qemu_root: Path, size: str, dry_run: bool = False) -> int:
    if not vm.image:
        raise ValueError(f"{vm.name} has no configured image")
    image = Path(vm.workdir) / vm.image
    qemu_img = qemu_root / "build" / "qemu-img"
    return run([str(qemu_img), "resize", str(image), size], dry_run=dry_run)


def install_command() -> str:
    return (
        "sudo apt update && sudo apt install -y "
        "cloud-image-utils vim-gtk opensbi qemu-system-misc u-boot-qemu "
        "gzip qemu-efi qemu-system-x86"
    )


def print_vm_summary(vm: VMConfig) -> None:
    print(f"[{vm.name}]")
    print(f"workdir: {vm.workdir}")
    print(f"qemu:    {vm.qemu_bin}")
    print(f"ssh:     {ssh_command(vm)}")
    print(f"pg:      localhost:{vm.pg_port} -> guest:5432")
    print(f"log:     {Path(vm.workdir) / vm.log_file}")
    print("start command:")
    print(textwrap.indent(quote_cmd([vm.qemu_bin] + vm.args), "  "))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Control QEMU VMs for lab1 Chapter 3 experiments.")
    parser.add_argument(
        "action",
        choices=[
            "list",
            "start",
            "stop",
            "status",
            "ssh",
            "print-start",
            "gen-user-data",
            "cloud-localds",
            "resize",
            "install-deps-cmd",
        ],
    )
    parser.add_argument("--arch", choices=["x86", "arm", "rv", "all"], default="all")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--qemu-root", type=Path, default=DEFAULT_QEMU_ROOT)
    parser.add_argument("--ssh-key", type=Path, default=DEFAULT_SSH_KEY)
    parser.add_argument("--user-data", type=Path, default=Path("user-data"))
    parser.add_argument("--user-data-img", type=Path, default=Path("user-data.img"))
    parser.add_argument("--cloud-user", default="ubuntu")
    parser.add_argument("--resize-size", default="150G")
    parser.add_argument("--ssh-user", default="ubuntu")
    parser.add_argument("--force", action="store_true", help="Use SIGKILL for stop.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    return parser.parse_args()


def selected_vms(all_configs: dict[str, VMConfig], arch: str) -> List[VMConfig]:
    if arch == "all":
        return [all_configs[name] for name in ("x86", "arm", "rv")]
    return [all_configs[arch]]


def main() -> int:
    args = parse_args()
    all_configs = configs(args.base_dir, args.qemu_root)
    vms = selected_vms(all_configs, args.arch)

    try:
        if args.action == "install-deps-cmd":
            print(install_command())
            return 0
        if args.action == "list":
            for vm in vms:
                print_vm_summary(vm)
            return 0
        if args.action == "start":
            for vm in vms:
                start_vm(vm, dry_run=args.dry_run)
            return 0
        if args.action == "stop":
            for vm in vms:
                stop_vm(vm, force=args.force, dry_run=args.dry_run)
            return 0
        if args.action == "status":
            for vm in vms:
                status_vm(vm)
            return 0
        if args.action == "ssh":
            for vm in vms:
                print(ssh_command(vm, user=args.ssh_user))
            return 0
        if args.action == "print-start":
            for vm in vms:
                print(quote_cmd([vm.qemu_bin] + vm.args))
            return 0
        if args.action == "gen-user-data":
            generate_cloud_init(args.user_data, args.ssh_key, user=args.cloud_user)
            return 0
        if args.action == "cloud-localds":
            return create_cloud_image(args.user_data, args.user_data_img, dry_run=args.dry_run)
        if args.action == "resize":
            for vm in vms:
                resize_image(vm, args.qemu_root, args.resize_size, dry_run=args.dry_run)
            return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
