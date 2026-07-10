from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from rvv_sft.config import CodexConfig, EndpointConfig, RejectedModelConfig
from rvv_sft.models import GenerationResult


def _normalize_chat_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(part for part in parts if part).strip()
    return ""


def _format_http_error(exc: urllib.error.HTTPError) -> str:
    body_excerpt = ""
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        body = ""
    if body:
        compact = " ".join(body.split())
        body_excerpt = compact[:500]
    message = f"HTTP Error {exc.code}: {exc.reason}"
    if body_excerpt:
        return f"{message} | {body_excerpt}"
    return message


def error_is_rate_limited(error: str) -> bool:
    normalized = " ".join(str(error or "").lower().split())
    if not normalized:
        return False
    return (
        "429 too many requests" in normalized
        or "http error 429" in normalized
        or "rate limit" in normalized
    )


class CodexProvider:
    def __init__(
        self,
        config: CodexConfig,
        *,
        working_dir: str | os.PathLike[str] | None = None,
        abort_controller: "CodexAbortController | None" = None,
    ) -> None:
        self.config = config
        self.working_dir = str(Path(working_dir).resolve()) if working_dir is not None else None
        self.abort_controller = abort_controller
        self._lock = threading.Lock()
        self._active_processes: dict[int, subprocess.Popen[str]] = {}
        self._aborted_process_tokens: set[int] = set()
        self._next_process_token = 0
        self._abort_requested = False
        self._abort_error_excerpt = ""
        if self.abort_controller is not None:
            self.abort_controller.register(self)

    def _abort_local_requests(self, *, error_excerpt: str = "") -> int:
        excerpt = str(error_excerpt or "").strip()[:500]
        with self._lock:
            if excerpt and not self._abort_error_excerpt:
                self._abort_error_excerpt = excerpt
            self._abort_requested = True
            active_items = list(self._active_processes.items())
            self._aborted_process_tokens.update(token for token, _ in active_items)
        for _, process in active_items:
            self._terminate_process(process)
        return len(active_items)

    def abort_requested(self) -> bool:
        if self.abort_controller is not None and self.abort_controller.abort_requested():
            return True
        with self._lock:
            return self._abort_requested

    def abort_error_excerpt(self) -> str:
        if self.abort_controller is not None:
            excerpt = self.abort_controller.abort_error_excerpt()
            if excerpt:
                return excerpt
        with self._lock:
            return self._abort_error_excerpt

    def abort_active_requests(self, *, error_excerpt: str = "") -> int:
        return self._abort_local_requests(error_excerpt=error_excerpt)

    def _register_process(self, process: subprocess.Popen[str]) -> int:
        with self._lock:
            self._next_process_token += 1
            token = self._next_process_token
            self._active_processes[token] = process
            return token

    def _unregister_process(self, token: int) -> None:
        with self._lock:
            self._active_processes.pop(token, None)

    def _consume_aborted_process(self, token: int) -> bool:
        with self._lock:
            if token not in self._aborted_process_tokens:
                return False
            self._aborted_process_tokens.remove(token)
            return True

    def _terminate_process(self, process: subprocess.Popen[str]) -> None:
        if process.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            try:
                process.terminate()
            except OSError:
                return
        try:
            process.wait(timeout=2.0)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (OSError, ProcessLookupError):
            try:
                process.kill()
            except OSError:
                return
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            return

    def generate(
        self,
        prompt: str,
        *,
        max_retries: int | None = None,
        abort_on_rate_limit: bool = False,
    ) -> GenerationResult:
        command = [
            self.config.binary,
            "exec",
            "--skip-git-repo-check",
        ]
        if self.working_dir:
            command.extend(["-C", self.working_dir])
        command.extend([
            "--sandbox",
            self.config.sandbox,
            "-m",
            self.config.model,
            *self.config.extra_args,
            "-",
        ])
        metadata = {
            "command": command,
            "prompt_length": len(prompt),
            "prompt_transport": "stdin",
            "working_dir_configured": bool(self.working_dir),
        }
        error = ""
        effective_max_retries = self.config.max_retries if max_retries is None else max(1, int(max_retries))
        for attempt in range(1, effective_max_retries + 1):
            if abort_on_rate_limit and self.abort_requested():
                aborted_error = self.abort_error_excerpt() or "aborted due to rate limit"
                return GenerationResult(
                    provider="codex",
                    model=self.config.model,
                    status="error",
                    error=aborted_error,
                    attempts=max(0, attempt - 1),
                    metadata=dict(
                        metadata,
                        rate_limited=error_is_rate_limited(aborted_error),
                        aborted=True,
                    ),
                )
            started = time.monotonic()
            try:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=self.working_dir,
                    text=True,
                    start_new_session=True,
                )
            except OSError as exc:
                error = str(exc)
                duration = time.monotonic() - started
                if attempt == effective_max_retries:
                    return GenerationResult(
                        provider="codex",
                        model=self.config.model,
                        status="error",
                        error=error,
                        attempts=attempt,
                        duration_s=duration,
                        metadata=dict(
                            metadata,
                            rate_limited=False,
                            timed_out=False,
                            returncode=None,
                        ),
                    )
                continue

            token = self._register_process(process)
            timed_out = False
            stdout = ""
            stderr = ""
            try:
                try:
                    stdout, stderr = process.communicate(
                        input=prompt,
                        timeout=self.config.timeout_s,
                    )
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self._terminate_process(process)
                    stdout, stderr = process.communicate()
            finally:
                aborted = self._consume_aborted_process(token)
                self._unregister_process(token)

            duration = time.monotonic() - started
            if timed_out:
                error = f"timed out after {self.config.timeout_s}s"
                if attempt == effective_max_retries:
                    return GenerationResult(
                        provider="codex",
                        model=self.config.model,
                        status="error",
                        error=error,
                        attempts=attempt,
                        duration_s=duration,
                        metadata=dict(
                            metadata,
                            rate_limited=False,
                            timed_out=True,
                            returncode=process.returncode,
                        ),
                    )
                continue

            stdout = (stdout or "").strip()
            stderr = (stderr or "").strip()
            if aborted and abort_on_rate_limit:
                aborted_error = self.abort_error_excerpt() or "aborted due to rate limit"
                return GenerationResult(
                    provider="codex",
                    model=self.config.model,
                    status="error",
                    error=aborted_error,
                    attempts=attempt,
                    duration_s=duration,
                    metadata=dict(
                        metadata,
                        rate_limited=error_is_rate_limited(aborted_error),
                        aborted=True,
                        timed_out=False,
                        returncode=process.returncode,
                    ),
                )

            if process.returncode == 0 and stdout:
                return GenerationResult(
                    provider="codex",
                    model=self.config.model,
                    status="ok",
                    content=stdout,
                    attempts=attempt,
                    duration_s=duration,
                    metadata=dict(
                        metadata,
                        rate_limited=False,
                        timed_out=False,
                        returncode=process.returncode,
                    ),
                )

            error = stderr or f"codex exited with {process.returncode}"
            rate_limited = error_is_rate_limited(error)
            result_metadata = dict(
                metadata,
                rate_limited=rate_limited,
                aborted=aborted,
                timed_out=False,
                returncode=process.returncode,
            )
            if abort_on_rate_limit and rate_limited:
                if self.abort_controller is not None:
                    self.abort_controller.abort_all(error_excerpt=error)
                else:
                    self._abort_local_requests(error_excerpt=error)
                return GenerationResult(
                    provider="codex",
                    model=self.config.model,
                    status="error",
                    error=error,
                    attempts=attempt,
                    duration_s=duration,
                    metadata=result_metadata,
                )
            if attempt == effective_max_retries:
                return GenerationResult(
                    provider="codex",
                    model=self.config.model,
                    status="error",
                    error=error,
                    attempts=attempt,
                    duration_s=duration,
                    metadata=result_metadata,
                )
        return GenerationResult(
            provider="codex",
            model=self.config.model,
            status="error",
            error=error or "unknown codex failure",
            attempts=effective_max_retries,
            metadata=dict(
                metadata,
                rate_limited=error_is_rate_limited(error),
                timed_out=False,
                returncode=None,
            ),
        )


class CodexAbortController:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._providers: set[CodexProvider] = set()
        self._abort_requested = False
        self._abort_error_excerpt = ""

    def register(self, provider: CodexProvider) -> None:
        with self._lock:
            self._providers.add(provider)

    def abort_requested(self) -> bool:
        with self._lock:
            return self._abort_requested

    def abort_error_excerpt(self) -> str:
        with self._lock:
            return self._abort_error_excerpt

    def abort_all(self, *, error_excerpt: str = "") -> int:
        excerpt = str(error_excerpt or "").strip()[:500]
        with self._lock:
            if excerpt and not self._abort_error_excerpt:
                self._abort_error_excerpt = excerpt
            self._abort_requested = True
            providers = list(self._providers)
        aborted_count = 0
        for provider in providers:
            aborted_count += provider._abort_local_requests(error_excerpt=excerpt)
        return aborted_count


class OpenAICompatibleProvider:
    def __init__(self, endpoint: EndpointConfig, config: RejectedModelConfig) -> None:
        self.endpoint = endpoint
        self.config = config

    def generate(self, prompt: str, system_prompt: str = "") -> GenerationResult:
        url = self.endpoint.base_url.rstrip("/") + "/chat/completions"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.endpoint.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
        }
        if self.config.max_completion_tokens > 0:
            payload["max_tokens"] = self.config.max_completion_tokens
        data = json.dumps(payload).encode("utf-8")

        error = ""
        for attempt in range(1, self.config.max_retries + 1):
            started = time.monotonic()
            request = urllib.request.Request(
                url=url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                    body = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                error = _format_http_error(exc)
                duration = time.monotonic() - started
                if attempt == self.config.max_retries:
                    return GenerationResult(
                        provider=self.endpoint.name,
                        model=self.endpoint.model,
                        status="error",
                        error=error,
                        attempts=attempt,
                        duration_s=duration,
                        metadata={"url": url},
                    )
                continue
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                error = str(exc)
                duration = time.monotonic() - started
                if attempt == self.config.max_retries:
                    return GenerationResult(
                        provider=self.endpoint.name,
                        model=self.endpoint.model,
                        status="error",
                        error=error,
                        attempts=attempt,
                        duration_s=duration,
                        metadata={"url": url},
                    )
                continue

            duration = time.monotonic() - started
            try:
                choice = body["choices"][0]["message"]["content"]
                content = _normalize_chat_content(choice)
            except (KeyError, IndexError, TypeError):
                error = "malformed response payload"
                if attempt == self.config.max_retries:
                    return GenerationResult(
                        provider=self.endpoint.name,
                        model=self.endpoint.model,
                        status="error",
                        error=error,
                        attempts=attempt,
                        duration_s=duration,
                        metadata={"url": url},
                    )
                continue

            if content:
                return GenerationResult(
                    provider=self.endpoint.name,
                    model=self.endpoint.model,
                    status="ok",
                    content=content,
                    attempts=attempt,
                    duration_s=duration,
                    metadata={"url": url},
                )

            error = "empty model response"
            if attempt == self.config.max_retries:
                return GenerationResult(
                    provider=self.endpoint.name,
                    model=self.endpoint.model,
                    status="error",
                    error=error,
                    attempts=attempt,
                    duration_s=duration,
                    metadata={"url": url},
                )
        return GenerationResult(
            provider=self.endpoint.name,
            model=self.endpoint.model,
            status="error",
            error=error or "unknown endpoint failure",
            attempts=self.config.max_retries,
            metadata={"url": url},
        )


class SimpleHTTPProvider:
    def __init__(self, endpoint: EndpointConfig, config: RejectedModelConfig) -> None:
        self.endpoint = endpoint
        self.config = config

    def generate(self, prompt: str, system_prompt: str = "") -> GenerationResult:
        url = self.endpoint.base_url.rstrip("/") + "/generate"
        payload = {
            "model": self.endpoint.model,
            "prompt": prompt,
            "system_prompt": system_prompt,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
        }
        if self.config.max_completion_tokens > 0:
            payload["max_tokens"] = self.config.max_completion_tokens
        data = json.dumps(payload).encode("utf-8")
        error = ""
        for attempt in range(1, self.config.max_retries + 1):
            started = time.monotonic()
            request = urllib.request.Request(
                url=url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                    body = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                error = _format_http_error(exc)
                duration = time.monotonic() - started
                if attempt == self.config.max_retries:
                    return GenerationResult(
                        provider=self.endpoint.name,
                        model=self.endpoint.model,
                        status="error",
                        error=error,
                        attempts=attempt,
                        duration_s=duration,
                        metadata={"url": url, "api_style": "simple_http"},
                    )
                continue
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                error = str(exc)
                duration = time.monotonic() - started
                if attempt == self.config.max_retries:
                    return GenerationResult(
                        provider=self.endpoint.name,
                        model=self.endpoint.model,
                        status="error",
                        error=error,
                        attempts=attempt,
                        duration_s=duration,
                        metadata={"url": url, "api_style": "simple_http"},
                    )
                continue

            duration = time.monotonic() - started
            content = _normalize_chat_content(body.get("text", body.get("content", "")))
            if content:
                return GenerationResult(
                    provider=self.endpoint.name,
                    model=self.endpoint.model,
                    status="ok",
                    content=content,
                    attempts=attempt,
                    duration_s=duration,
                    metadata={"url": url, "api_style": "simple_http"},
                )

            error = str(body.get("error", "empty model response"))
            if attempt == self.config.max_retries:
                return GenerationResult(
                    provider=self.endpoint.name,
                    model=self.endpoint.model,
                    status="error",
                    error=error,
                    attempts=attempt,
                    duration_s=duration,
                    metadata={"url": url, "api_style": "simple_http"},
                )
        return GenerationResult(
            provider=self.endpoint.name,
            model=self.endpoint.model,
            status="error",
            error=error or "unknown endpoint failure",
            attempts=self.config.max_retries,
            metadata={"url": url, "api_style": "simple_http"},
        )


def build_rejected_provider(endpoint: EndpointConfig, config: RejectedModelConfig):
    if endpoint.api_style == "simple_http":
        return SimpleHTTPProvider(endpoint, config)
    return OpenAICompatibleProvider(endpoint, config)
