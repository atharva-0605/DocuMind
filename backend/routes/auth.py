"""Stage 6 Phase 6.2 FastAPI authentication, profile settings, and real dashboard statistics routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Request, Response, status

from backend.dependencies import (
    get_auth_service,
    get_current_auth_session,
    get_request_id,
)
from backend.schemas import (
    AuthChangePasswordRequest,
    AuthChangePasswordResponse,
    AuthLoginRequest,
    AuthLogoutResponse,
    AuthProfileUpdateRequest,
    AuthRegisterRequest,
    AuthSessionResponse,
    AuthUserProfileSchema,
    DashboardSummaryResponse,
    ErrorResponse,
)
from backend.services.auth_service import (
    AuthenticatedSession,
    AuthService,
    extract_bearer_token,
)

router = APIRouter(prefix="/auth", tags=["Stage 6 Authentication"])

_NO_STORE_HEADERS = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
}

_AUTH_ERROR_RESPONSES = {
    status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
    status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse},
    status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
    status.HTTP_409_CONFLICT: {"model": ErrorResponse},
    status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
    status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
}


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    response_model=AuthSessionResponse,
    responses=_AUTH_ERROR_RESPONSES,
    summary="Register a new persistent user account and start an authenticated session",
)
def register_account(
    response: Response,
    body: AuthRegisterRequest,
    request_id: str = Depends(get_request_id),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthSessionResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return auth_service.register_user(body=body, api_request_id=request_id)


@router.post(
    "/login",
    response_model=AuthSessionResponse,
    responses=_AUTH_ERROR_RESPONSES,
    summary="Sign in with email and password and issue a Bearer authentication session",
)
def login_account(
    request: Request,
    response: Response,
    body: AuthLoginRequest,
    request_id: str = Depends(get_request_id),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthSessionResponse:
    response.headers.update(_NO_STORE_HEADERS)
    client_ip = request.client.host if (request.client and request.client.host) else "127.0.0.1"
    return auth_service.login_user(body=body, client_ip=client_ip, api_request_id=request_id)


@router.post(
    "/logout",
    response_model=AuthLogoutResponse,
    responses=_AUTH_ERROR_RESPONSES,
    summary="Revoke the active authentication session and clear transient workflows",
)
def logout_account(
    response: Response,
    authorization: str | None = Header(default=None, alias="Authorization"),
    request_id: str = Depends(get_request_id),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthLogoutResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return auth_service.logout_session(
        raw_token=extract_bearer_token(authorization),
        api_request_id=request_id,
    )


@router.get(
    "/me",
    response_model=AuthUserProfileSchema,
    responses=_AUTH_ERROR_RESPONSES,
    summary="Return the authenticated user's profile and preferences",
)
def get_current_user_profile(
    response: Response,
    auth: AuthenticatedSession = Depends(get_current_auth_session),
) -> AuthUserProfileSchema:
    response.headers.update(_NO_STORE_HEADERS)
    return auth.to_profile_schema()


@router.patch(
    "/me",
    response_model=AuthUserProfileSchema,
    responses=_AUTH_ERROR_RESPONSES,
    summary="Update the authenticated user's display name or privacy preferences",
)
def update_current_user_profile(
    response: Response,
    body: AuthProfileUpdateRequest,
    auth: AuthenticatedSession = Depends(get_current_auth_session),
    request_id: str = Depends(get_request_id),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthUserProfileSchema:
    response.headers.update(_NO_STORE_HEADERS)
    return auth_service.update_profile(auth=auth, body=body, api_request_id=request_id)


@router.post(
    "/change-password",
    response_model=AuthChangePasswordResponse,
    responses=_AUTH_ERROR_RESPONSES,
    summary="Verify current password, set new Argon2id password, and revoke existing sessions",
)
def change_current_user_password(
    response: Response,
    body: AuthChangePasswordRequest,
    auth: AuthenticatedSession = Depends(get_current_auth_session),
    request_id: str = Depends(get_request_id),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthChangePasswordResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return auth_service.change_password(auth=auth, body=body, api_request_id=request_id)


@router.get(
    "/dashboard",
    response_model=DashboardSummaryResponse,
    responses=_AUTH_ERROR_RESPONSES,
    summary="Return real user-scoped PostgreSQL document statistics and recent activity history",
)
def get_authenticated_dashboard_summary(
    response: Response,
    auth: AuthenticatedSession = Depends(get_current_auth_session),
    request_id: str = Depends(get_request_id),
    auth_service: AuthService = Depends(get_auth_service),
) -> DashboardSummaryResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return auth_service.get_dashboard_summary(auth=auth, api_request_id=request_id)
