"""Stage 6 Phase 6.2 PostgreSQL-backed authentication, session lifecycle, and persistent history service."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
import psycopg
from psycopg import sql

from backend.config import Settings
from backend.schemas import (
    AuthChangePasswordRequest,
    AuthChangePasswordResponse,
    AuthLoginRequest,
    AuthLogoutResponse,
    AuthProfileUpdateRequest,
    AuthRegisterRequest,
    AuthSessionResponse,
    AuthUserProfileSchema,
    DashboardCategoryStatSchema,
    DashboardDocumentItemSchema,
    DashboardHistoryItemSchema,
    DashboardSummaryResponse,
)
from backend.utils.exceptions import APIError
from ml.config import DOCUMENT_CLASSES, UNKNOWN_CLASS
from ml.rag.config import RAGSettings, resolve_rag_settings
from ml.rag.database import (
    DatabaseConfigurationError,
    _validate_identifier,
    get_db_connection,
    initialize_database_schema,
)

_logger = logging.getLogger("docusafe.api.auth")

_VALID_CATEGORIES: frozenset[str] = frozenset(DOCUMENT_CLASSES) | {UNKNOWN_CLASS}
_VALID_HISTORY_OPS: frozenset[str] = frozenset(
    {
        "classification",
        "pii_masking",
        "analysis",
        "rag_index",
        "rag_qa",
        "agent_workflow",
        "document_delete",
    }
)
_ALLOWED_PREF_KEYS: frozenset[str] = frozenset(
    {
        "default_masking_mode",
        "include_indian_pii",
        "detection_profile",
        "always_require_human_approval",
        "ui_density",
    }
)
_DEFAULT_USER_PREFERENCES: dict[str, Any] = {
    "default_masking_mode": "entity_replacement",
    "include_indian_pii": True,
    "detection_profile": "hybrid_document_aware",
    "always_require_human_approval": True,
}

_PASSWORD_HASHER = PasswordHasher()
_DUMMY_ARGON2_HASH = _PASSWORD_HASHER.hash("docusafe-timing-normalization-guard-v1")


def hash_auth_token(raw_token: str) -> str:
    """Compute SHA-256 hex digest of an opaque authentication bearer token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def extract_bearer_token(authorization_header: str | None) -> str | None:
    """Extract opaque bearer token from HTTP Authorization header without logging secrets."""
    if not authorization_header:
        return None
    parts = authorization_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def _sanitize_preferences(raw: Any, *, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize and bound user preferences JSONB payload safely."""
    merged = dict(_DEFAULT_USER_PREFERENCES)
    if isinstance(base, dict):
        for k, v in base.items():
            if k in _ALLOWED_PREF_KEYS:
                merged[k] = v
    if not isinstance(raw, dict):
        return merged

    for k, v in raw.items():
        if k not in _ALLOWED_PREF_KEYS:
            raise APIError(
                422,
                "INVALID_PREFERENCES_KEY",
                f"Unsupported preference setting {k!r}.",
            )
        if k == "default_masking_mode":
            if v not in ("entity_replacement", "partial_masking", "complete_redaction"):
                raise APIError(422, "INVALID_PREFERENCE_VALUE", "Unsupported default_masking_mode.")
        elif k in ("include_indian_pii", "always_require_human_approval"):
            if not isinstance(v, bool):
                raise APIError(422, "INVALID_PREFERENCE_VALUE", f"{k} must be a boolean.")
        elif k == "detection_profile":
            if not isinstance(v, str) or len(v) > 64:
                raise APIError(422, "INVALID_PREFERENCE_VALUE", "Invalid detection_profile value.")
        elif k == "ui_density":
            if v not in ("comfortable", "compact"):
                raise APIError(422, "INVALID_PREFERENCE_VALUE", "Unsupported ui_density value.")
        merged[k] = v
    return merged


@dataclass(frozen=True)
class AuthenticatedSession:
    """Server-verified authenticated user and session context attached to API requests."""

    user_id: str
    session_id: str
    full_name: str
    email: str
    account_status: str
    preferences: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    expires_at: datetime

    def to_profile_schema(self) -> AuthUserProfileSchema:
        """Convert authenticated context to response-safe user profile schema."""
        return AuthUserProfileSchema(
            user_id=self.user_id,
            full_name=self.full_name,
            email=self.email,
            account_status=self.account_status,
            preferences=dict(self.preferences),
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


class AuthService:
    """Handles persistent registration, Argon2id credentials, session tokens, and document history."""

    def __init__(
        self,
        settings: Settings,
        *,
        rag_settings: RAGSettings | None = None,
        dsn: str | None = None,
        schema_name: str | None = None,
    ) -> None:
        self.settings = settings
        self._rag_settings = rag_settings
        self._dsn = dsn
        self._schema_override = schema_name
        self._schema_lock = threading.Lock()
        self._schema_ready = False
        self._rate_lock = threading.Lock()
        self._failed_attempts: dict[str, list[float]] = {}
        self._invalidation_callbacks: list[Callable[[str, str], None]] = []

    def _effective_rag_settings(self) -> RAGSettings:
        return self._rag_settings or resolve_rag_settings()

    def _effective_schema(self) -> str:
        cfg = self._effective_rag_settings()
        return _validate_identifier(self._schema_override or cfg.db_schema)

    def register_session_invalidation_callback(
        self, callback: Callable[[str, str], None]
    ) -> None:
        """Register callback(session_id, user_id) invoked on logout, expiry, or password reset."""
        self._invalidation_callbacks.append(callback)

    def _notify_session_invalidated(self, session_id: str, user_id: str) -> None:
        for cb in list(self._invalidation_callbacks):
            try:
                cb(session_id, user_id)
            except Exception as exc:  # pragma: no cover - defensive isolation
                _logger.warning("Auth invalidation callback failed: %s", type(exc).__name__)

    def ensure_schema_ready(self, *, raise_on_failure: bool = True) -> bool:
        """Ensure versioned PostgreSQL auth/history migrations are applied once cleanly."""
        if self._schema_ready:
            return True
        with self._schema_lock:
            if self._schema_ready:
                return True
            try:
                status = initialize_database_schema(
                    settings=self._effective_rag_settings(),
                    dsn=self._dsn,
                    schema_name=self._schema_override,
                )
                if status.ready:
                    self._schema_ready = True
                    return True
                if raise_on_failure:
                    raise APIError(
                        503,
                        "AUTH_DATABASE_UNAVAILABLE",
                        "PostgreSQL authentication store is not ready.",
                    )
                return False
            except APIError:
                raise
            except (DatabaseConfigurationError, psycopg.Error, OSError) as exc:
                _logger.warning("Auth database initialization unavailable: %s", type(exc).__name__)
                if raise_on_failure:
                    raise APIError(
                        503,
                        "AUTH_DATABASE_UNAVAILABLE",
                        "PostgreSQL authentication store is currently unavailable.",
                    ) from exc
                return False

    def _connect(self):
        self.ensure_schema_ready(raise_on_failure=True)
        try:
            return get_db_connection(
                settings=self._effective_rag_settings(),
                dsn=self._dsn,
                register_pgvector=False,
            )
        except (DatabaseConfigurationError, psycopg.Error, OSError) as exc:
            _logger.warning("Auth database connection failed: %s", type(exc).__name__)
            raise APIError(
                503,
                "AUTH_DATABASE_UNAVAILABLE",
                "PostgreSQL authentication store is currently unavailable.",
            ) from exc

    def _verify_password(self, stored_hash: str, candidate_password: str) -> bool:
        try:
            return bool(_PASSWORD_HASHER.verify(stored_hash, candidate_password))
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    def _check_login_rate_limit(self, *, client_ip: str, normalized_email: str) -> None:
        now = time.monotonic()
        window = float(self.settings.auth_login_rate_limit_window_seconds)
        limit = int(self.settings.auth_login_rate_limit_attempts)
        ip_limit = max(limit * 3, 15)
        user_key = f"login:{client_ip}:{normalized_email}"
        ip_key = f"ip:{client_ip}"
        with self._rate_lock:
            user_ts = [t for t in self._failed_attempts.get(user_key, []) if (now - t) < window]
            ip_ts = [t for t in self._failed_attempts.get(ip_key, []) if (now - t) < window]
            if user_ts:
                self._failed_attempts[user_key] = user_ts
            else:
                self._failed_attempts.pop(user_key, None)
            if ip_ts:
                self._failed_attempts[ip_key] = ip_ts
            else:
                self._failed_attempts.pop(ip_key, None)

            if len(user_ts) >= limit or len(ip_ts) >= ip_limit:
                raise APIError(
                    429,
                    "AUTH_RATE_LIMITED",
                    "Too many failed sign-in attempts. Please wait a minute before retrying.",
                )

    def _record_login_failure(self, *, client_ip: str, normalized_email: str) -> None:
        now = time.monotonic()
        window = float(self.settings.auth_login_rate_limit_window_seconds)
        user_key = f"login:{client_ip}:{normalized_email}"
        ip_key = f"ip:{client_ip}"
        with self._rate_lock:
            for key in (user_key, ip_key):
                recent = [t for t in self._failed_attempts.get(key, []) if (now - t) < window]
                recent.append(now)
                self._failed_attempts[key] = recent

    def _clear_login_failures(self, *, client_ip: str, normalized_email: str) -> None:
        with self._rate_lock:
            self._failed_attempts.pop(f"login:{client_ip}:{normalized_email}", None)

    def register_user(
        self,
        *,
        body: AuthRegisterRequest,
        api_request_id: str,
    ) -> AuthSessionResponse:
        """Create a persistent Argon2id user account and issue an authenticated session."""
        schema = self._effective_schema()
        user_uuid = uuid.uuid4()
        normalized_email = body.email.strip().lower()
        pw_hash = _PASSWORD_HASHER.hash(body.password)
        prefs = dict(_DEFAULT_USER_PREFERENCES)

        session_id = f"auth_{secrets.token_hex(12)}"
        raw_token = secrets.token_urlsafe(32)
        token_digest = hash_auth_token(raw_token)
        ttl_sec = float(self.settings.auth_session_ttl_seconds)
        now_utc = datetime.now(timezone.utc)
        expires_at = now_utc + timedelta(seconds=ttl_sec)

        try:
            with self._connect() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            sql.SQL(
                                """
                                INSERT INTO {schema}.users (
                                    user_id, full_name, email, normalized_email,
                                    password_hash, account_status, preferences, created_at, updated_at
                                )
                                VALUES (%s, %s, %s, %s, %s, 'active', %s::jsonb, %s, %s)
                                RETURNING created_at, updated_at;
                                """
                            ).format(schema=sql.Identifier(schema)),
                            (
                                user_uuid,
                                body.full_name,
                                normalized_email,
                                normalized_email,
                                pw_hash,
                                json.dumps(prefs),
                                now_utc,
                                now_utc,
                            ),
                        )
                        u_row = cur.fetchone()
                        assert u_row is not None
                        cur.execute(
                            sql.SQL(
                                """
                                INSERT INTO {schema}.auth_sessions (
                                    session_id, user_id, token_digest, created_at, expires_at, revoked_at
                                )
                                VALUES (%s, %s, %s, %s, %s, NULL);
                                """
                            ).format(schema=sql.Identifier(schema)),
                            (session_id, user_uuid, token_digest, now_utc, expires_at),
                        )
        except psycopg.errors.UniqueViolation as exc:
            raise APIError(
                409,
                "EMAIL_ALREADY_REGISTERED",
                "An account with this email address already exists.",
            ) from exc
        except psycopg.Error as exc:
            _logger.error("User registration DB failure request_id=%s err=%s", api_request_id, type(exc).__name__)
            raise APIError(
                503,
                "AUTH_DATABASE_UNAVAILABLE",
                "Unable to complete registration right now.",
            ) from exc

        _logger.info(
            "Registered persistent user request_id=%s user_id=%s session_id=%s",
            api_request_id,
            user_uuid,
            session_id,
        )
        return AuthSessionResponse(
            request_id=api_request_id,
            session_id=session_id,
            access_token=raw_token,
            token_type="Bearer",
            expires_in_seconds=ttl_sec,
            expires_at=expires_at,
            user=AuthUserProfileSchema(
                user_id=str(user_uuid),
                full_name=body.full_name,
                email=normalized_email,
                account_status="active",
                preferences=prefs,
                created_at=u_row[0],
                updated_at=u_row[1],
            ),
        )

    def login_user(
        self,
        *,
        body: AuthLoginRequest,
        client_ip: str,
        api_request_id: str,
    ) -> AuthSessionResponse:
        """Verify email/password credentials, enforce login rate limiting, and issue session."""
        normalized_email = body.email.strip().lower()
        self._check_login_rate_limit(client_ip=client_ip, normalized_email=normalized_email)
        schema = self._effective_schema()

        try:
            with self._connect() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            sql.SQL(
                                """
                                SELECT user_id, full_name, email, password_hash, account_status,
                                       preferences, created_at, updated_at
                                FROM {schema}.users
                                WHERE normalized_email = %s;
                                """
                            ).format(schema=sql.Identifier(schema)),
                            (normalized_email,),
                        )
                        row = cur.fetchone()

                    if row is None:
                        # Constant-time Argon2 verification against dummy hash
                        self._verify_password(_DUMMY_ARGON2_HASH, body.password)
                        self._record_login_failure(client_ip=client_ip, normalized_email=normalized_email)
                        raise APIError(401, "INVALID_CREDENTIALS", "Invalid email or password.")

                    user_uuid, full_name, email, pw_hash, acct_status, raw_prefs, created_at, updated_at = row
                    password_ok = self._verify_password(str(pw_hash), body.password)
                    if not password_ok or acct_status != "active":
                        self._record_login_failure(client_ip=client_ip, normalized_email=normalized_email)
                        raise APIError(401, "INVALID_CREDENTIALS", "Invalid email or password.")

                    self._clear_login_failures(client_ip=client_ip, normalized_email=normalized_email)

                    session_id = f"auth_{secrets.token_hex(12)}"
                    raw_token = secrets.token_urlsafe(32)
                    token_digest = hash_auth_token(raw_token)
                    ttl_sec = float(self.settings.auth_session_ttl_seconds)
                    now_utc = datetime.now(timezone.utc)
                    expires_at = now_utc + timedelta(seconds=ttl_sec)

                    with conn.cursor() as cur:
                        if _PASSWORD_HASHER.check_needs_rehash(str(pw_hash)):
                            cur.execute(
                                sql.SQL(
                                    "UPDATE {schema}.users SET password_hash = %s, updated_at = NOW() WHERE user_id = %s;"
                                ).format(schema=sql.Identifier(schema)),
                                (_PASSWORD_HASHER.hash(body.password), user_uuid),
                            )
                        cur.execute(
                            sql.SQL(
                                """
                                INSERT INTO {schema}.auth_sessions (
                                    session_id, user_id, token_digest, created_at, expires_at, revoked_at
                                )
                                VALUES (%s, %s, %s, %s, %s, NULL);
                                """
                            ).format(schema=sql.Identifier(schema)),
                            (session_id, user_uuid, token_digest, now_utc, expires_at),
                        )
        except APIError:
            raise
        except psycopg.Error as exc:
            _logger.error("User login DB failure request_id=%s err=%s", api_request_id, type(exc).__name__)
            raise APIError(
                503,
                "AUTH_DATABASE_UNAVAILABLE",
                "PostgreSQL authentication store is currently unavailable.",
            ) from exc

        prefs = _sanitize_preferences(raw_prefs if isinstance(raw_prefs, dict) else {})
        _logger.info(
            "User signed in request_id=%s user_id=%s session_id=%s",
            api_request_id,
            user_uuid,
            session_id,
        )
        return AuthSessionResponse(
            request_id=api_request_id,
            session_id=session_id,
            access_token=raw_token,
            token_type="Bearer",
            expires_in_seconds=ttl_sec,
            expires_at=expires_at,
            user=AuthUserProfileSchema(
                user_id=str(user_uuid),
                full_name=str(full_name),
                email=str(email),
                account_status=str(acct_status),
                preferences=prefs,
                created_at=created_at,
                updated_at=updated_at,
            ),
        )

    def authenticate_token(self, raw_token: str | None) -> AuthenticatedSession:
        """Validate bearer session token against SHA-256 digest, expiry, and revocation status."""
        if not raw_token or not raw_token.strip():
            raise APIError(
                401,
                "AUTHENTICATION_REQUIRED",
                "Authentication is required. Sign in and provide a Bearer token.",
            )
        token_digest = hash_auth_token(raw_token.strip())
        schema = self._effective_schema()
        now_utc = datetime.now(timezone.utc)

        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL(
                            """
                            SELECT s.session_id, s.expires_at, s.revoked_at,
                                   u.user_id, u.full_name, u.email, u.account_status,
                                   u.preferences, u.created_at, u.updated_at
                            FROM {schema}.auth_sessions s
                            JOIN {schema}.users u ON s.user_id = u.user_id
                            WHERE s.token_digest = %s;
                            """
                        ).format(schema=sql.Identifier(schema)),
                        (token_digest,),
                    )
                    row = cur.fetchone()
        except APIError:
            raise
        except psycopg.Error as exc:
            _logger.warning("Token validation DB error: %s", type(exc).__name__)
            raise APIError(
                503,
                "AUTH_DATABASE_UNAVAILABLE",
                "PostgreSQL authentication store is currently unavailable.",
            ) from exc

        if row is None:
            raise APIError(401, "INVALID_AUTH_TOKEN", "Invalid authentication session token.")

        (
            session_id,
            expires_at,
            revoked_at,
            user_uuid,
            full_name,
            email,
            acct_status,
            raw_prefs,
            created_at,
            updated_at,
        ) = row
        uid_str = str(user_uuid)

        if revoked_at is not None:
            raise APIError(401, "AUTH_SESSION_REVOKED", "Authentication session has been revoked.")

        if expires_at <= now_utc:
            self._notify_session_invalidated(str(session_id), uid_str)
            raise APIError(
                401,
                "AUTH_SESSION_EXPIRED",
                "Authentication session has expired; please sign in again.",
            )

        if acct_status != "active":
            raise APIError(403, "ACCOUNT_DISABLED", "Account is disabled.")

        return AuthenticatedSession(
            user_id=uid_str,
            session_id=str(session_id),
            full_name=str(full_name),
            email=str(email),
            account_status=str(acct_status),
            preferences=_sanitize_preferences(raw_prefs if isinstance(raw_prefs, dict) else {}),
            created_at=created_at,
            updated_at=updated_at,
            expires_at=expires_at,
        )

    def logout_session(
        self,
        *,
        raw_token: str | None,
        api_request_id: str,
    ) -> AuthLogoutResponse:
        """Revoke active auth session and clean transient workflows while preserving indexed documents."""
        auth = self.authenticate_token(raw_token)
        schema = self._effective_schema()

        try:
            with self._connect() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            sql.SQL(
                                """
                                UPDATE {schema}.auth_sessions
                                SET revoked_at = NOW()
                                WHERE session_id = %s AND revoked_at IS NULL;
                                """
                            ).format(schema=sql.Identifier(schema)),
                            (auth.session_id,),
                        )
        except APIError:
            raise
        except psycopg.Error as exc:
            _logger.error("Logout DB error request_id=%s err=%s", api_request_id, type(exc).__name__)
            raise APIError(
                503,
                "AUTH_DATABASE_UNAVAILABLE",
                "Unable to revoke session cleanly.",
            ) from exc

        self._notify_session_invalidated(auth.session_id, auth.user_id)
        _logger.info(
            "User signed out request_id=%s user_id=%s session_id=%s",
            api_request_id,
            auth.user_id,
            auth.session_id,
        )
        return AuthLogoutResponse(
            request_id=api_request_id,
            logged_out=True,
            session_id=auth.session_id,
            message="Signed out and revoked authentication session. Persistent documents remain stored safely.",
        )

    def update_profile(
        self,
        *,
        auth: AuthenticatedSession,
        body: AuthProfileUpdateRequest,
        api_request_id: str,
    ) -> AuthUserProfileSchema:
        """Update authenticated user's display name and persisted preferences."""
        if body.full_name is None and body.preferences is None:
            return auth.to_profile_schema()

        new_name = body.full_name if body.full_name is not None else auth.full_name
        new_prefs = (
            _sanitize_preferences(body.preferences, base=auth.preferences)
            if body.preferences is not None
            else dict(auth.preferences)
        )
        schema = self._effective_schema()
        user_uuid = uuid.UUID(auth.user_id)

        try:
            with self._connect() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            sql.SQL(
                                """
                                UPDATE {schema}.users
                                SET full_name = %s,
                                    preferences = %s::jsonb,
                                    updated_at = NOW()
                                WHERE user_id = %s
                                RETURNING full_name, email, account_status, preferences, created_at, updated_at;
                                """
                            ).format(schema=sql.Identifier(schema)),
                            (new_name, json.dumps(new_prefs), user_uuid),
                        )
                        row = cur.fetchone()
                        if row is None:
                            raise APIError(404, "USER_NOT_FOUND", "User account was not found.")
        except APIError:
            raise
        except psycopg.Error as exc:
            _logger.error("Profile update DB failure request_id=%s err=%s", api_request_id, type(exc).__name__)
            raise APIError(
                503,
                "AUTH_DATABASE_UNAVAILABLE",
                "Unable to save profile updates right now.",
            ) from exc

        _logger.info("Updated user profile request_id=%s user_id=%s", api_request_id, auth.user_id)
        return AuthUserProfileSchema(
            user_id=auth.user_id,
            full_name=str(row[0]),
            email=str(row[1]),
            account_status=str(row[2]),
            preferences=_sanitize_preferences(row[3] if isinstance(row[3], dict) else {}),
            created_at=row[4],
            updated_at=row[5],
        )

    def change_password(
        self,
        *,
        auth: AuthenticatedSession,
        body: AuthChangePasswordRequest,
        api_request_id: str,
    ) -> AuthChangePasswordResponse:
        """Verify current password, update Argon2id hash, and revoke all existing sessions."""
        if body.new_password == body.current_password:
            raise APIError(
                400,
                "PASSWORD_UNCHANGED",
                "New password must differ from your current password.",
            )
        schema = self._effective_schema()
        user_uuid = uuid.UUID(auth.user_id)
        new_hash = _PASSWORD_HASHER.hash(body.new_password)

        try:
            with self._connect() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            sql.SQL(
                                "SELECT password_hash FROM {schema}.users WHERE user_id = %s;"
                            ).format(schema=sql.Identifier(schema)),
                            (user_uuid,),
                        )
                        row = cur.fetchone()
                    if row is None:
                        raise APIError(404, "USER_NOT_FOUND", "User account was not found.")

                    if not self._verify_password(str(row[0]), body.current_password):
                        raise APIError(
                            401,
                            "INVALID_CURRENT_PASSWORD",
                            "Current password is incorrect.",
                        )

                    with conn.cursor() as cur:
                        cur.execute(
                            sql.SQL(
                                """
                                UPDATE {schema}.users
                                SET password_hash = %s, updated_at = NOW()
                                WHERE user_id = %s;
                                """
                            ).format(schema=sql.Identifier(schema)),
                            (new_hash, user_uuid),
                        )
                        cur.execute(
                            sql.SQL(
                                """
                                UPDATE {schema}.auth_sessions
                                SET revoked_at = NOW()
                                WHERE user_id = %s AND revoked_at IS NULL
                                RETURNING session_id;
                                """
                            ).format(schema=sql.Identifier(schema)),
                            (user_uuid,),
                        )
                        revoked_rows = cur.fetchall()
        except APIError:
            raise
        except psycopg.Error as exc:
            _logger.error("Change password DB failure request_id=%s err=%s", api_request_id, type(exc).__name__)
            raise APIError(
                503,
                "AUTH_DATABASE_UNAVAILABLE",
                "Unable to update password right now.",
            ) from exc

        revoked_ids = [str(r[0]) for r in revoked_rows]
        for sid in revoked_ids:
            self._notify_session_invalidated(sid, auth.user_id)

        _logger.info(
            "Password changed and sessions revoked request_id=%s user_id=%s revoked_count=%d",
            api_request_id,
            auth.user_id,
            len(revoked_ids),
        )
        return AuthChangePasswordResponse(
            request_id=api_request_id,
            password_changed=True,
            revoked_sessions_count=len(revoked_ids),
            reauthentication_required=True,
            message="Password updated. All existing sessions were revoked; please sign in again.",
        )

    def record_document_history(
        self,
        *,
        owner_id: str,
        document_name: str,
        operation_type: str,
        document_category: str = UNKNOWN_CLASS,
        processing_status: str = "completed",
        document_id: str | None = None,
        pii_entities_masked: int = 0,
        chunk_count: int = 0,
    ) -> None:
        """Persist sanitized document operation metadata for authenticated user accounts."""
        try:
            user_uuid = uuid.UUID(str(owner_id))
        except (ValueError, TypeError):
            # Legacy ephemeral dev_owner_* accounts are not persistent users.
            return

        if operation_type not in _VALID_HISTORY_OPS:
            return
        cat = document_category if document_category in _VALID_CATEGORIES else UNKNOWN_CLASS
        clean_name = (document_name or "document").strip().splitlines()[0][:200] or "document"
        clean_status = (processing_status or "completed").strip()[:64] or "completed"
        history_id = f"hist_{secrets.token_hex(12)}"
        schema = self._effective_schema()

        try:
            with self._connect() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            sql.SQL(
                                """
                                INSERT INTO {schema}.document_history (
                                    history_id, user_id, document_id, document_name,
                                    operation_type, document_category, processing_status,
                                    pii_entities_masked, chunk_count
                                )
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                                """
                            ).format(schema=sql.Identifier(schema)),
                            (
                                history_id,
                                user_uuid,
                                document_id,
                                clean_name,
                                operation_type,
                                cat,
                                clean_status,
                                max(0, int(pii_entities_masked)),
                                max(0, int(chunk_count)),
                            ),
                        )
        except Exception as exc:  # pragma: no cover - best-effort audit trail must not crash API flow
            _logger.warning("Failed to record document history: %s", type(exc).__name__)

    def get_dashboard_summary(
        self,
        *,
        auth: AuthenticatedSession,
        api_request_id: str,
    ) -> DashboardSummaryResponse:
        """Query real user-scoped PostgreSQL counts, category distribution, and activity history."""
        schema = self._effective_schema()
        user_uuid = uuid.UUID(auth.user_id)

        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL(
                            """
                            SELECT COUNT(*), COALESCE(SUM(chunk_count), 0)
                            FROM {schema}.documents
                            WHERE owner_id = %s;
                            """
                        ).format(schema=sql.Identifier(schema)),
                        (auth.user_id,),
                    )
                    totals_row = cur.fetchone()
                    total_docs = int(totals_row[0]) if totals_row else 0
                    total_chunks = int(totals_row[1]) if totals_row else 0

                    cur.execute(
                        sql.SQL(
                            """
                            SELECT document_category, COUNT(*), COALESCE(SUM(chunk_count), 0)
                            FROM {schema}.documents
                            WHERE owner_id = %s
                            GROUP BY document_category
                            ORDER BY COUNT(*) DESC, document_category ASC;
                            """
                        ).format(schema=sql.Identifier(schema)),
                        (auth.user_id,),
                    )
                    categories = [
                        DashboardCategoryStatSchema(
                            category=str(r[0]),
                            document_count=int(r[1]),
                            chunk_count=int(r[2]),
                        )
                        for r in cur.fetchall()
                    ]

                    cur.execute(
                        sql.SQL(
                            """
                            SELECT document_id, document_name, document_category, chunk_count, created_at
                            FROM {schema}.documents
                            WHERE owner_id = %s
                            ORDER BY created_at DESC
                            LIMIT 10;
                            """
                        ).format(schema=sql.Identifier(schema)),
                        (auth.user_id,),
                    )
                    recent_docs = [
                        DashboardDocumentItemSchema(
                            document_id=str(r[0]),
                            document_name=str(r[1]),
                            document_category=str(r[2]),
                            chunk_count=int(r[3]),
                            created_at=r[4],
                        )
                        for r in cur.fetchall()
                    ]

                    cur.execute(
                        sql.SQL(
                            """
                            SELECT COUNT(*), COALESCE(SUM(pii_entities_masked), 0)
                            FROM {schema}.document_history
                            WHERE user_id = %s;
                            """
                        ).format(schema=sql.Identifier(schema)),
                        (user_uuid,),
                    )
                    hist_count_row = cur.fetchone()
                    total_history = int(hist_count_row[0]) if hist_count_row else 0
                    total_pii_masked = int(hist_count_row[1]) if hist_count_row else 0

                    cur.execute(
                        sql.SQL(
                            """
                            SELECT history_id, document_id, document_name, operation_type,
                                   document_category, processing_status, pii_entities_masked,
                                   chunk_count, created_at
                            FROM {schema}.document_history
                            WHERE user_id = %s
                            ORDER BY created_at DESC
                            LIMIT 15;
                            """
                        ).format(schema=sql.Identifier(schema)),
                        (user_uuid,),
                    )
                    recent_history = [
                        DashboardHistoryItemSchema(
                            history_id=str(r[0]),
                            document_id=(str(r[1]) if r[1] is not None else None),
                            document_name=str(r[2]),
                            operation_type=str(r[3]),
                            document_category=str(r[4]),
                            processing_status=str(r[5]),
                            pii_entities_masked=int(r[6]),
                            chunk_count=int(r[7]),
                            created_at=r[8],
                        )
                        for r in cur.fetchall()
                    ]
        except APIError:
            raise
        except psycopg.Error as exc:
            _logger.error("Dashboard query DB failure request_id=%s err=%s", api_request_id, type(exc).__name__)
            raise APIError(
                503,
                "AUTH_DATABASE_UNAVAILABLE",
                "PostgreSQL workspace statistics are currently unavailable.",
            ) from exc

        return DashboardSummaryResponse(
            request_id=api_request_id,
            user_id=auth.user_id,
            total_documents=total_docs,
            total_chunks=total_chunks,
            total_history_events=total_history,
            total_pii_entities_masked=total_pii_masked,
            categories=categories,
            recent_documents=recent_docs,
            recent_history=recent_history,
            backend_ready=True,
            database_ready=self._schema_ready,
            production_approved=False,
        )
