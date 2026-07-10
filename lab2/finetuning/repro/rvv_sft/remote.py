from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rvv_sft.config import ProjectConfig


@dataclass
class RemoteExecutionResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float


class RemoteRunner(Protocol):
    def run_job(
        self,
        session_name: str,
        files: dict[str, str],
        script_text: str,
        timeout_s: int,
    ) -> RemoteExecutionResult:
        ...


class ParamikoRemoteRunner:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self._paramiko = None

    def _connect(self):
        if self._paramiko is None:
            import paramiko  # type: ignore

            self._paramiko = paramiko
        password = os.environ.get(self.config.remote.password_env)
        if not password:
            raise RuntimeError(
                f"missing SSH password in environment variable {self.config.remote.password_env}"
            )
        client = self._paramiko.SSHClient()
        client.set_missing_host_key_policy(self._paramiko.AutoAddPolicy())
        client.connect(
            hostname=self.config.remote.host,
            port=self.config.remote.port,
            username=self.config.remote.user,
            password=password,
            timeout=self.config.remote.connect_timeout_s,
        )
        return client

    def run_job(
        self,
        session_name: str,
        files: dict[str, str],
        script_text: str,
        timeout_s: int,
    ) -> RemoteExecutionResult:
        started = time.monotonic()
        remote_dir = f"{self.config.remote.remote_base_dir}/{session_name}"
        client = self._connect()
        try:
            stdin, stdout, stderr = client.exec_command(f"mkdir -p {shlex.quote(remote_dir)}")
            stdout.channel.recv_exit_status()
            sftp = client.open_sftp()
            try:
                for name, content in {**files, "job.sh": script_text}.items():
                    remote_path = f"{remote_dir}/{name}"
                    with sftp.file(remote_path, "w") as handle:
                        handle.write(content)
                    sftp.chmod(remote_path, 0o755)
            finally:
                sftp.close()

            command = f"cd {shlex.quote(remote_dir)} && bash job.sh"
            stdin, stdout, stderr = client.exec_command(command, timeout=timeout_s)
            exit_code = stdout.channel.recv_exit_status()
            return RemoteExecutionResult(
                exit_code=exit_code,
                stdout=stdout.read().decode("utf-8"),
                stderr=stderr.read().decode("utf-8"),
                duration_s=time.monotonic() - started,
            )
        finally:
            client.close()


class SSHPassRemoteRunner:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.password = os.environ.get(config.remote.password_env)
        if not self.password:
            raise RuntimeError(
                f"missing SSH password in environment variable {config.remote.password_env}"
            )
        if not shutil.which("sshpass"):
            raise RuntimeError("sshpass is required when paramiko is unavailable")

    def _base_ssh(self) -> list[str]:
        return [
            "sshpass",
            "-p",
            self.password,
            "ssh",
            "-o",
            "StrictHostKeyChecking=no",
            "-p",
            str(self.config.remote.port),
            f"{self.config.remote.user}@{self.config.remote.host}",
        ]

    def _base_scp(self) -> list[str]:
        return [
            "sshpass",
            "-p",
            self.password,
            "scp",
            "-o",
            "StrictHostKeyChecking=no",
            "-P",
            str(self.config.remote.port),
        ]

    def run_job(
        self,
        session_name: str,
        files: dict[str, str],
        script_text: str,
        timeout_s: int,
    ) -> RemoteExecutionResult:
        started = time.monotonic()
        remote_dir = f"{self.config.remote.remote_base_dir}/{session_name}"
        upload_root = self.config.paths.artifact_dir / "runtime_uploads" / session_name
        upload_root.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [*self._base_ssh(), f"mkdir -p {shlex.quote(remote_dir)}"],
            capture_output=True,
            text=True,
            check=True,
        )
        local_files = {**files, "job.sh": script_text}
        for name, content in local_files.items():
            local_path = upload_root / name
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_text(content, encoding="utf-8")
            subprocess.run(
                [
                    *self._base_scp(),
                    str(local_path),
                    f"{self.config.remote.user}@{self.config.remote.host}:{remote_dir}/{name}",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
        completed = subprocess.run(
            [*self._base_ssh(), f"cd {shlex.quote(remote_dir)} && bash job.sh"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return RemoteExecutionResult(
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_s=time.monotonic() - started,
        )


class LocalShellRunner:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def run_job(
        self,
        session_name: str,
        files: dict[str, str],
        script_text: str,
        timeout_s: int,
    ) -> RemoteExecutionResult:
        started = time.monotonic()
        temp_root = self.config.paths.artifact_dir / "local_runner"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{session_name}_", dir=temp_root) as temp_dir:
            work_dir = Path(temp_dir)
            for name, content in {**files, "job.sh": script_text}.items():
                local_path = work_dir / name
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_text(content, encoding="utf-8")
                local_path.chmod(0o755)
            try:
                completed = subprocess.run(
                    ["bash", "job.sh"],
                    cwd=work_dir,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                return RemoteExecutionResult(
                    exit_code=completed.returncode,
                    stdout=completed.stdout,
                    stderr=completed.stderr,
                    duration_s=time.monotonic() - started,
                )
            except subprocess.TimeoutExpired as exc:
                stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8")
                stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8")
                return RemoteExecutionResult(
                    exit_code=124,
                    stdout=stdout,
                    stderr=stderr,
                    duration_s=time.monotonic() - started,
                )


def create_local_runner(config: ProjectConfig) -> RemoteRunner:
    return LocalShellRunner(config)


def create_remote_runner(config: ProjectConfig) -> RemoteRunner:
    if importlib.util.find_spec("paramiko") is not None:
        return ParamikoRemoteRunner(config)
    return SSHPassRemoteRunner(config)
