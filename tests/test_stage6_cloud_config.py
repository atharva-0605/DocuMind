"""Stage 6 Phase 6.7.2 tests for cloud launcher, Streamlit Secrets bridge, and Neon compatibility."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from frontend.config import (
    is_embedded_backend_enabled,
    resolve_backend_startup_timeout_seconds,
)
from frontend.services.backend_launcher import (
    ManagedBackendManager,
    _sanitize_diagnostic,
    parse_loopback_backend_target,
    sync_streamlit_secrets_to_env,
)
from ml.rag.config import RAGSettings
from ml.rag.database import _resolve_connect_kwargs, initialize_database_schema


def test_sync_streamlit_secrets_to_env_preserves_existing_and_skips_nested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXISTING_KEY", "from_env")
    monkeypatch.delenv("CLOUD_BOOL_FLAG", raising=False)
    monkeypatch.delenv("CLOUD_TIMEOUT", raising=False)
    monkeypatch.delenv("CLOUD_STR", raising=False)

    fake_secrets = {
        "EXISTING_KEY": "from_secrets_should_not_override",
        "CLOUD_BOOL_FLAG": True,
        "CLOUD_TIMEOUT": 15,
        "CLOUD_STR": "neon_value",
        "nested_section": {"subkey": "ignored"},
        "list_val": ["a", "b"],
    }
    applied = sync_streamlit_secrets_to_env(secrets_obj=fake_secrets)
    assert applied == 3
    assert os.environ["EXISTING_KEY"] == "from_env"
    assert os.environ["CLOUD_BOOL_FLAG"] == "true"
    assert os.environ["CLOUD_TIMEOUT"] == "15"
    assert os.environ["CLOUD_STR"] == "neon_value"
    assert "nested_section" not in os.environ


def test_embedded_launcher_disabled_by_default_and_loopback_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("DOCUSAFE_EMBEDDED_BACKEND", raising=False)
    monkeypatch.delenv("DOCUSAFE_BACKEND_STARTUP_TIMEOUT_SECONDS", raising=False)
    assert is_embedded_backend_enabled() is False
    assert resolve_backend_startup_timeout_seconds() == 90.0

    mgr = ManagedBackendManager(runtime_dir=tmp_path)
    disabled = mgr.ensure_running(base_url="http://127.0.0.1:8000", api_prefix="/api/v1")
    assert disabled.enabled is False
    assert disabled.status == "disabled"
    assert disabled.running is False

    assert parse_loopback_backend_target("http://127.0.0.1:8000") == ("127.0.0.1", 8000)
    assert parse_loopback_backend_target("http://localhost:8123") == ("localhost", 8123)
    with pytest.raises(ValueError, match="loopback"):
        parse_loopback_backend_target("https://example.com")
    with pytest.raises(ValueError, match="http://"):
        parse_loopback_backend_target("https://127.0.0.1:8000")

    monkeypatch.setenv("DOCUSAFE_EMBEDDED_BACKEND", "true")
    bad_cfg = mgr.ensure_running(base_url="https://remote.example.com", api_prefix="/api/v1")
    assert bad_cfg.status == "misconfigured"
    assert bad_cfg.running is False


def test_managed_launcher_single_worker_duplicate_guard_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DOCUSAFE_EMBEDDED_BACKEND", "true")
    mgr = ManagedBackendManager(runtime_dir=tmp_path)

    # 1. Existing external /health avoids spawning duplicate Uvicorn
    spawn_calls: list[Any] = []
    monkeypatch.setattr("frontend.services.backend_launcher.subprocess.Popen", lambda *a, **kw: spawn_calls.append(a))
    monkeypatch.setattr(
        "frontend.services.backend_launcher._probe_endpoint",
        lambda url, timeout=1.0: (True, 200, {"ready": True}),
    )
    reused = mgr.ensure_running(base_url="http://127.0.0.1:8911", api_prefix="/api/v1")
    assert reused.running is True
    assert reused.ready is True
    assert reused.managed is False
    assert spawn_calls == []

    # 2. Fresh start spawns single --workers 1 Uvicorn, reuses on 2nd call, cleans up on shutdown
    probe_state = {"calls": 0}

    class _FakeProc:
        def __init__(self) -> None:
            self.pid = 424242
            self.returncode: int | None = None
            self.terminated = False

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = -9

        def wait(self, timeout: float | None = None) -> int:
            return 0 if self.returncode is None else self.returncode

    fake_proc = _FakeProc()
    cmds: list[list[str]] = []

    def _fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProc:
        cmds.append(list(cmd))
        return fake_proc

    def _fake_probe(url: str, timeout: float = 1.0) -> tuple[bool, int | None, dict[str, Any]]:
        probe_state["calls"] += 1
        # Initial pre-spawn probe fails, post-spawn /health and /ready succeed
        if probe_state["calls"] == 1:
            return False, None, {}
        return True, 200, {"ready": True}

    monkeypatch.setattr("frontend.services.backend_launcher.subprocess.Popen", _fake_popen)
    monkeypatch.setattr("frontend.services.backend_launcher._probe_endpoint", _fake_probe)
    monkeypatch.setattr("frontend.services.backend_launcher._is_port_accepting_connections", lambda h, p: False)

    started = mgr.ensure_running(base_url="http://127.0.0.1:8912", api_prefix="/api/v1", startup_timeout_seconds=5.0)
    assert started.running is True
    assert started.ready is True
    assert started.managed is True
    assert started.just_started is True
    assert started.pid == 424242
    assert len(cmds) == 1
    assert "--workers" in cmds[0] and cmds[0][cmds[0].index("--workers") + 1] == "1"
    assert "--app-dir" in cmds[0]

    # Second call reuses live managed process without spawning again
    second = mgr.ensure_running(base_url="http://127.0.0.1:8912", api_prefix="/api/v1")
    assert second.running is True
    assert second.just_started is False
    assert len(cmds) == 1

    mgr.cleanup()
    assert fake_proc.terminated is True
    assert not (tmp_path / "documind_uvicorn_8912.pid").exists()


def test_launcher_diagnostic_redacts_secrets() -> None:
    msg = _sanitize_diagnostic(
        "Failed connecting postgresql://user:secretpass@ep-cool.neon.tech/neondb with AIzaMockKeySecret12345"
    )
    assert msg is not None
    assert "secretpass" not in msg
    assert "AIzaMockKeySecret" not in msg
    assert "[REDACTED_DSN]" in msg
    assert "[REDACTED_KEY]" in msg


def test_neon_tls_timeout_and_safe_extension_init(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = RAGSettings(
        _env_file=None,
        database_url="postgresql://user:pass@ep-cool-demo-123.us-east-2.aws.neon.tech/neondb",
        db_connect_timeout_seconds=15,
    )
    kw = _resolve_connect_kwargs(cfg, cfg.database_url.get_secret_value())
    assert kw == {"connect_timeout": 15, "sslmode": "require"}

    # Explicit DSN sslmode is respected rather than overridden
    kw_explicit = _resolve_connect_kwargs(
        cfg,
        "postgresql://user:pass@ep-cool-demo-123.us-east-2.aws.neon.tech/neondb?sslmode=verify-full",
    )
    assert kw_explicit == {"connect_timeout": 15}

    # Loopback local PostgreSQL leaves sslmode unset unless RAG_DB_SSLMODE is configured
    local_kw = _resolve_connect_kwargs(cfg, "postgresql://docusafe:pw@127.0.0.1:5432/docusafe_rag")
    assert local_kw == {"connect_timeout": 15}

    cfg_ssl = RAGSettings(
        _env_file=None,
        database_url="postgresql://docusafe:pw@127.0.0.1:5432/docusafe_rag",
        db_sslmode="prefer",
    )
    assert _resolve_connect_kwargs(cfg_ssl, cfg_ssl.database_url.get_secret_value())["sslmode"] == "prefer"
    assert cfg_ssl.sanitized_summary()["db_sslmode"] == "prefer"

    # Mock connection verifying CREATE EXTENSION is skipped when vector is already installed
    executed_sql: list[str] = []

    class _FakeCursor:
        def __init__(self) -> None:
            self._last_sql = ""

        def execute(self, stmt: Any, params: Any = None) -> None:
            text = str(stmt)
            self._last_sql = text
            executed_sql.append(text)

        def fetchone(self) -> tuple[Any, ...] | None:
            if "FROM pg_extension" in self._last_sql:
                return ("public",)
            return None

        def __enter__(self) -> "_FakeCursor":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    class _FakeTx:
        def __enter__(self) -> "_FakeTx":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    class _FakeConn:
        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

        def transaction(self) -> _FakeTx:
            return _FakeTx()

        def close(self) -> None:
            return None

        def __enter__(self) -> "_FakeConn":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_ready = MagicMock()
    monkeypatch.setattr("ml.rag.database.get_db_connection", lambda **_kw: _FakeConn())
    monkeypatch.setattr("ml.rag.database.check_database_readiness", lambda **_kw: fake_ready)

    res = initialize_database_schema(settings=cfg)
    assert res is fake_ready
    assert not any("CREATE EXTENSION" in s for s in executed_sql)
    assert any("document_chunks" in s for s in executed_sql)
