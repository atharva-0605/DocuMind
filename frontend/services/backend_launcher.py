"""Opt-in managed single-worker Uvicorn launcher and Streamlit Secrets bridge."""

from __future__ import annotations

import atexit
import hashlib
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import streamlit as st

from frontend.config import (
    is_embedded_backend_enabled,
    resolve_api_prefix,
    resolve_backend_base_url,
    resolve_backend_startup_timeout_seconds,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SECRET_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z\-_]{10,}")
_SECRET_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._\-]{10,}", re.IGNORECASE)
_SECRET_DSN_RE = re.compile(r"postgres(?:ql)?://[^\s\"']+", re.IGNORECASE)
_BACKEND_ENV_PREFIXES = (
    "DOCUSAFE_",
    "RAG_",
    "GENAI_",
    "GEMINI_",
    "GOOGLE_",
    "AGENT_",
    "ADK_",
    "API_",
    "MAX_",
    "MODELS_",
    "DATA_",
    "TESSERACT_",
    "ALLOW_LEGACY_",
    "AUTH_",
    "CORS_",
    "LANGCHAIN_",
    "LANGSMITH_",
)
_SECRETS_SYNC_LOCK = threading.Lock()
_SYNCED_SECRETS_VALUES: dict[str, str] = {}
_MANAGED_REAL_SECRET_KEYS: set[str] = set()


@dataclass(frozen=True)
class BackendLaunchStatus:
    """Non-secret status snapshot for opt-in embedded FastAPI process lifecycle."""

    enabled: bool
    managed: bool
    running: bool
    ready: bool
    status: str
    pid: int | None
    base_url: str
    just_started: bool = False
    detail: str | None = None


def _sanitize_diagnostic(raw: str | None, *, max_len: int = 220) -> str | None:
    if not raw:
        return None
    cleaned = _SECRET_API_KEY_RE.sub("[REDACTED_KEY]", str(raw))
    cleaned = _SECRET_BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _SECRET_DSN_RE.sub("[REDACTED_DSN]", cleaned)
    first_line = " ".join(cleaned.splitlines()).strip()
    return first_line[:max_len] or None


def _compute_backend_env_fingerprint(env: Mapping[str, str] | None = None) -> str:
    """Compute a non-secret SHA-256 hash of active backend/AI config env vars and synced secrets."""
    source = env if env is not None else os.environ
    with _SECRETS_SYNC_LOCK:
        synced_keys = set(_SYNCED_SECRETS_VALUES.keys())
    hasher = hashlib.sha256()
    relevant = sorted(
        k
        for k in source.keys()
        if k in synced_keys or k.startswith(_BACKEND_ENV_PREFIXES)
    )
    for k in relevant:
        hasher.update(k.encode("utf-8"))
        hasher.update(b"=")
        hasher.update(str(source.get(k, "")).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def sync_streamlit_secrets_to_env(*, secrets_obj: Any | None = None) -> int:
    """Promote and refresh root-level scalar Streamlit Secrets into os.environ without logging.

    Preserves external OS environment overrides that did not originate from Streamlit Secrets,
    while allowing updated Secrets values (including booleans) to replace stale secret-managed
    environment values cleanly.
    """
    using_real_secrets = secrets_obj is None
    src = secrets_obj
    if src is None:
        try:
            src = st.secrets
        except Exception:
            return 0

    try:
        items = list(src.items())
    except Exception:
        return 0

    applied = 0
    seen_real_keys: set[str] = set()
    with _SECRETS_SYNC_LOCK:
        for raw_key, raw_val in items:
            if not isinstance(raw_key, str):
                continue
            key = raw_key.strip()
            if not key:
                continue
            if isinstance(raw_val, (Mapping, list, tuple, set)):
                continue
            if isinstance(raw_val, bool):
                serialized = "true" if raw_val else "false"
            elif isinstance(raw_val, (str, int, float)):
                serialized = str(raw_val)
            else:
                continue

            if using_real_secrets:
                seen_real_keys.add(key)

            prev_synced = _SYNCED_SECRETS_VALUES.get(key)
            current_env = os.environ.get(key)
            if key not in os.environ:
                os.environ[key] = serialized
                _SYNCED_SECRETS_VALUES[key] = serialized
                if using_real_secrets:
                    _MANAGED_REAL_SECRET_KEYS.add(key)
                applied += 1
            elif prev_synced is not None and current_env == prev_synced:
                if serialized != prev_synced:
                    os.environ[key] = serialized
                    _SYNCED_SECRETS_VALUES[key] = serialized
                    applied += 1
            elif using_real_secrets and current_env == serialized:
                # Streamlit Secrets._parse() promotes str/int/float keys into os.environ
                # before items() returns; track them so subsequent updates (e.g. bool) apply.
                _SYNCED_SECRETS_VALUES[key] = serialized
                _MANAGED_REAL_SECRET_KEYS.add(key)

        if using_real_secrets:
            removed_keys = [k for k in list(_MANAGED_REAL_SECRET_KEYS) if k not in seen_real_keys]
            for key in removed_keys:
                prev_synced = _SYNCED_SECRETS_VALUES.pop(key, None)
                _MANAGED_REAL_SECRET_KEYS.discard(key)
                if prev_synced is not None and os.environ.get(key) == prev_synced:
                    os.environ.pop(key, None)
                    applied += 1
    return applied


def parse_loopback_backend_target(base_url: str) -> tuple[str, int]:
    """Validate and extract loopback bind host and port for embedded FastAPI startup."""
    parsed = urlparse(str(base_url or "").strip().rstrip("/"))
    if parsed.scheme != "http":
        raise ValueError("Embedded backend launcher requires an http:// loopback URL.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or (parsed.path and parsed.path != "/"):
        raise ValueError("Embedded backend URL must be a bare origin without credentials, path, or query.")
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Embedded backend launcher only binds loopback hosts (127.0.0.1 / localhost), not {host!r}."
        )
    port = parsed.port or 8000
    bind_host = "127.0.0.1" if host == "::1" else host
    return bind_host, int(port)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            process_query_limited_information = 0x1000
            handle = kernel32.OpenProcess(process_query_limited_information, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259  # STILL_ACTIVE
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _is_port_accepting_connections(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _probe_endpoint(url: str, *, timeout: float = 1.2) -> tuple[bool, int | None, dict[str, Any]]:
    try:
        resp = httpx.get(url, timeout=timeout)
        try:
            payload = resp.json()
            if not isinstance(payload, dict):
                payload = {}
        except ValueError:
            payload = {}
        return True, resp.status_code, payload
    except httpx.HTTPError:
        return False, None, {}


def _read_sanitized_log_tail(log_path: Path, *, max_bytes: int = 2048) -> str | None:
    try:
        if not log_path.is_file():
            return None
        with log_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes), os.SEEK_SET)
            tail = fh.read().decode("utf-8", errors="replace").strip()
        return _sanitize_diagnostic(tail.splitlines()[-1] if tail else None)
    except OSError:
        return None


def _terminate_pid_best_effort(pid: int, *, timeout: float = 3.0) -> None:
    """Terminate a stale launcher-owned child PID safely across POSIX and Windows."""
    if pid <= 0 or not _is_pid_alive(pid):
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(1.0, float(timeout)),
                check=False,
            )
            return
        except Exception:
            pass
    try:
        os.kill(pid, getattr(signal, "SIGTERM", 15))
    except OSError:
        return
    deadline = time.monotonic() + max(0.5, float(timeout))
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return
        time.sleep(0.1)
    sigkill = getattr(signal, "SIGKILL", None)
    if sigkill is not None:
        try:
            os.kill(pid, sigkill)
        except OSError:
            pass


class ManagedBackendManager:
    """Process-wide manager ensuring at most one local Uvicorn worker per port."""

    def __init__(self, *, runtime_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._runtime_dir = runtime_dir or Path(tempfile.gettempdir())
        self._process: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None
        self._log_path: Path | None = None
        self._pid_file: Path | None = None
        self._fp_file: Path | None = None
        self._env_fingerprint: str | None = None
        self._atexit_registered = False
        self._last_status: BackendLaunchStatus | None = None

    @property
    def is_warm(self) -> bool:
        return bool(self._last_status is not None and self._last_status.running)

    def _register_cleanup(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.cleanup)
            self._atexit_registered = True

    def _pid_path(self, port: int) -> Path:
        return self._runtime_dir / f"documind_uvicorn_{port}.pid"

    def _fingerprint_path(self, port: int) -> Path:
        return self._runtime_dir / f"documind_uvicorn_{port}.envfp"

    def _spawn_lock_path(self, port: int) -> Path:
        return self._runtime_dir / f"documind_uvicorn_{port}.spawn.lock"

    def _log_file_path(self, port: int) -> Path:
        return self._runtime_dir / f"documind_uvicorn_{port}.log"

    def _read_live_pid_file(self, pid_path: Path) -> int | None:
        try:
            if not pid_path.is_file():
                return None
            raw = pid_path.read_text(encoding="utf-8").strip()
            pid = int(raw)
        except Exception:
            return None
        if _is_pid_alive(pid):
            return pid
        try:
            pid_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    def _terminate_owned_process(self) -> None:
        proc = self._process
        self._process = None
        self._env_fingerprint = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None
        if self._pid_file is not None:
            try:
                self._pid_file.unlink(missing_ok=True)
            except OSError:
                pass
            self._pid_file = None
        if self._fp_file is not None:
            try:
                self._fp_file.unlink(missing_ok=True)
            except OSError:
                pass
            self._fp_file = None

    def cleanup(self) -> None:
        """Terminate any managed FastAPI child process cleanly on shutdown."""
        with self._lock:
            self._terminate_owned_process()
            self._last_status = None

    def _poll_readiness(
        self,
        *,
        base_url: str,
        api_prefix: str,
        timeout_seconds: float,
        managed: bool,
        pid: int | None,
        just_started: bool,
    ) -> BackendLaunchStatus:
        health_url = f"{base_url}{api_prefix}/health"
        ready_url = f"{base_url}{api_prefix}/ready"
        deadline = time.monotonic() + max(1.0, float(timeout_seconds))

        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                code = self._process.returncode
                tail = _read_sanitized_log_tail(self._log_path) if self._log_path else None
                self._terminate_owned_process()
                detail = f"Backend exited prematurely with code {code}."
                if tail:
                    detail = f"{detail} ({tail})"
                status = BackendLaunchStatus(
                    enabled=True,
                    managed=managed,
                    running=False,
                    ready=False,
                    status="failed",
                    pid=None,
                    base_url=base_url,
                    just_started=False,
                    detail=_sanitize_diagnostic(detail),
                )
                self._last_status = status
                return status

            ok, code, _ = _probe_endpoint(health_url, timeout=1.0)
            if ok and code == 200:
                r_ok, r_code, r_payload = _probe_endpoint(ready_url, timeout=1.5)
                is_ready = bool(r_ok and r_code == 200 and r_payload.get("ready") is True)
                status = BackendLaunchStatus(
                    enabled=True,
                    managed=managed,
                    running=True,
                    ready=is_ready,
                    status="ready" if is_ready else "degraded",
                    pid=pid,
                    base_url=base_url,
                    just_started=just_started,
                    detail=None if is_ready else "Backend is running, but /ready reported degraded or 503.",
                )
                self._last_status = status
                return status

            time.sleep(0.35)

        if managed:
            self._terminate_owned_process()
        status = BackendLaunchStatus(
            enabled=True,
            managed=managed,
            running=False,
            ready=False,
            status="timeout",
            pid=None,
            base_url=base_url,
            just_started=False,
            detail=f"Timed out after {timeout_seconds:.0f}s waiting for embedded backend /health.",
        )
        self._last_status = status
        return status

    def ensure_running(
        self,
        *,
        base_url: str | None = None,
        api_prefix: str | None = None,
        startup_timeout_seconds: float | None = None,
    ) -> BackendLaunchStatus:
        """Start a single managed local Uvicorn worker if opted in and not already running."""
        eff_base = (base_url or resolve_backend_base_url()).rstrip("/")
        eff_prefix = (api_prefix or resolve_api_prefix()).rstrip("/")
        if not eff_prefix.startswith("/"):
            eff_prefix = "/" + eff_prefix

        if not is_embedded_backend_enabled():
            status = BackendLaunchStatus(
                enabled=False,
                managed=False,
                running=False,
                ready=False,
                status="disabled",
                pid=None,
                base_url=eff_base,
            )
            self._last_status = status
            return status

        try:
            bind_host, port = parse_loopback_backend_target(eff_base)
        except ValueError as exc:
            status = BackendLaunchStatus(
                enabled=True,
                managed=False,
                running=False,
                ready=False,
                status="misconfigured",
                pid=None,
                base_url=eff_base,
                detail=str(exc),
            )
            self._last_status = status
            return status

        timeout_s = (
            float(startup_timeout_seconds)
            if startup_timeout_seconds is not None
            else resolve_backend_startup_timeout_seconds()
        )
        health_url = f"{eff_base}{eff_prefix}/health"
        ready_url = f"{eff_base}{eff_prefix}/ready"

        current_fp = _compute_backend_env_fingerprint(os.environ)

        with self._lock:
            pid_path = self._pid_path(port)
            fp_path = self._fingerprint_path(port)

            # 1. Reuse existing healthy process owned by this manager unless runtime config changed
            if self._process is not None and self._process.poll() is None:
                if self._env_fingerprint == current_fp:
                    ok, code, _ = _probe_endpoint(health_url, timeout=1.0)
                    if ok and code == 200:
                        r_ok, r_code, r_payload = _probe_endpoint(ready_url, timeout=1.5)
                        is_ready = bool(r_ok and r_code == 200 and r_payload.get("ready") is True)
                        status = BackendLaunchStatus(
                            enabled=True,
                            managed=True,
                            running=True,
                            ready=is_ready,
                            status="ready" if is_ready else "degraded",
                            pid=self._process.pid,
                            base_url=eff_base,
                            just_started=False,
                            detail=None if is_ready else "Backend is running, but /ready reported degraded or 503.",
                        )
                        self._last_status = status
                        return status
                else:
                    # Streamlit Secrets / environment changed; replace stale child process cleanly
                    self._terminate_owned_process()
                    release_deadline = time.monotonic() + 2.5
                    while time.monotonic() < release_deadline and _is_port_accepting_connections(bind_host, port, timeout=0.15):
                        time.sleep(0.1)

            # 1b. Replace an orphaned previously-managed child if its recorded env fingerprint differs
            existing_pid = self._read_live_pid_file(pid_path)
            if existing_pid is not None and fp_path.is_file():
                try:
                    recorded_fp = fp_path.read_text(encoding="utf-8").strip()
                except OSError:
                    recorded_fp = ""
                if recorded_fp and recorded_fp != current_fp:
                    _terminate_pid_best_effort(existing_pid, timeout=3.0)
                    for cleanup_p in (pid_path, fp_path):
                        try:
                            cleanup_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                    release_deadline = time.monotonic() + 2.5
                    while time.monotonic() < release_deadline and _is_port_accepting_connections(bind_host, port, timeout=0.15):
                        time.sleep(0.1)
                    existing_pid = None

            # 2. Reuse already-running backend on target loopback port (prevents duplicate spawn)
            ok, code, _ = _probe_endpoint(health_url, timeout=0.8)
            if ok and code == 200:
                r_ok, r_code, r_payload = _probe_endpoint(ready_url, timeout=1.2)
                is_ready = bool(r_ok and r_code == 200 and r_payload.get("ready") is True)
                status = BackendLaunchStatus(
                    enabled=True,
                    managed=False,
                    running=True,
                    ready=is_ready,
                    status="ready" if is_ready else "degraded",
                    pid=existing_pid if existing_pid is not None else self._read_live_pid_file(pid_path),
                    base_url=eff_base,
                    just_started=False,
                    detail=None if is_ready else "Existing backend running, but /ready reported degraded or 503.",
                )
                self._last_status = status
                return status

            # 3. Guard against duplicate startup via atomic spawn lock & live PID / busy port check
            if existing_pid is not None or _is_port_accepting_connections(bind_host, port):
                return self._poll_readiness(
                    base_url=eff_base,
                    api_prefix=eff_prefix,
                    timeout_seconds=min(timeout_s, 15.0),
                    managed=False,
                    pid=existing_pid,
                    just_started=False,
                )

            spawn_lock = self._spawn_lock_path(port)
            lock_fd: int | None = None
            try:
                lock_fd = os.open(str(spawn_lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(lock_fd, str(os.getpid()).encode("ascii"))
            except FileExistsError:
                # Another thread/process is currently launching Uvicorn; wait for its /health
                return self._poll_readiness(
                    base_url=eff_base,
                    api_prefix=eff_prefix,
                    timeout_seconds=min(timeout_s, 20.0),
                    managed=False,
                    pid=self._read_live_pid_file(pid_path),
                    just_started=False,
                )

            try:
                self._terminate_owned_process()
                log_path = self._log_file_path(port)
                self._log_path = log_path
                try:
                    self._log_handle = log_path.open("wb")
                    stdout_target: Any = self._log_handle
                except OSError:
                    self._log_handle = None
                    stdout_target = subprocess.DEVNULL

                cmd = [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "backend.main:app",
                    "--app-dir",
                    str(_PROJECT_ROOT),
                    "--host",
                    bind_host,
                    "--port",
                    str(port),
                    "--workers",
                    "1",
                ]
                child_env = os.environ.copy()
                child_env["PYTHONUNBUFFERED"] = "1"
                existing_pp = child_env.get("PYTHONPATH", "").strip()
                root_str = str(_PROJECT_ROOT)
                child_env["PYTHONPATH"] = (
                    f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str
                )
                popen_kwargs: dict[str, Any] = {
                    "cwd": root_str,
                    "env": child_env,
                    "stdin": subprocess.DEVNULL,
                    "stdout": stdout_target,
                    "stderr": subprocess.STDOUT,
                }
                if os.name == "nt":
                    popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

                self._process = subprocess.Popen(cmd, **popen_kwargs)
                self._env_fingerprint = current_fp
                self._pid_file = pid_path
                self._fp_file = fp_path
                try:
                    pid_path.write_text(str(self._process.pid), encoding="utf-8")
                    fp_path.write_text(current_fp, encoding="utf-8")
                except OSError:
                    pass
                self._register_cleanup()

                return self._poll_readiness(
                    base_url=eff_base,
                    api_prefix=eff_prefix,
                    timeout_seconds=timeout_s,
                    managed=True,
                    pid=self._process.pid,
                    just_started=True,
                )
            finally:
                if lock_fd is not None:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass
                    try:
                        spawn_lock.unlink(missing_ok=True)
                    except OSError:
                        pass


@st.cache_resource(max_entries=1)
def get_managed_backend_manager() -> ManagedBackendManager:
    """Return the process-wide cached FastAPI launcher instance."""
    return ManagedBackendManager()


def ensure_embedded_backend_running() -> BackendLaunchStatus:
    """Sync Streamlit Secrets and start/verify the single managed FastAPI worker if enabled."""
    sync_streamlit_secrets_to_env()
    manager = get_managed_backend_manager()
    return manager.ensure_running()
