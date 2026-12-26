"""Current-user identity endpoint.

Returns the username and role of the session attached to the request, so
the Vue frontend can render role-aware navigation / RBAC guards without
having to scrape cookies or replay /login.

The auth middleware already produces the canonical 401 response for
unauthenticated API requests, so this handler only deals with the
authenticated case.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from argus.dashboard.api_contracts import MeResponse
from argus.dashboard.api_response import (
    ApiEnvelope,
    ErrorCode,
    api_error,
    api_typed_success,
)
from argus.dashboard.auth import verify_password

router = APIRouter()


def _lookup_identity_details(
    db: object | None,
    username: str,
    role: str,
) -> tuple[str | None, bool]:
    """Fetch display_name and bootstrap admin password state off the event loop."""
    if db is None:
        return None, False

    display_name: str | None = None
    record = None
    try:
        record = db.get_user(username)
    except Exception:
        record = None
    if record is not None:
        raw_display = getattr(record, "display_name", None)
        if raw_display:
            display_name = str(raw_display)

    requires_password_change = False
    if role == "admin":
        admin_record = record if username == "admin" else None
        if admin_record is None and username != "admin":
            try:
                admin_record = db.get_user("admin")
            except Exception:
                admin_record = None
        if (
            admin_record is not None
            and bool(getattr(admin_record, "active", False))
        ):
            pw_hash = getattr(admin_record, "password_hash", None)
            if isinstance(pw_hash, str) and pw_hash:
                requires_password_change = verify_password("admin", pw_hash)

    return display_name, requires_password_change


@router.get("", response_model=ApiEnvelope[MeResponse])
async def get_me(request: Request) -> JSONResponse:
    """Return the current session user's identity in the API envelope.

    Response (200):
        {"code": 0, "msg": "ok", "data": {
            "username": str,
            "role": str,
            "display_name": str?,
            "auth_enabled": bool,
            "auth_method": str,
            "requires_password_change": bool,
        }}

    ``display_name`` is omitted when the user record has no display name
    (or when the principal is not backed by a DB row, e.g. the
    auth-disabled "system" user or the legacy X-API-Token "api" user).

    Unauthenticated callers never reach this handler — the AuthMiddleware
    short-circuits with the canonical ``{code,msg,data}`` error (401).
    """
    user = getattr(request.state, "user", None) or {}
    username = user.get("username") if isinstance(user, dict) else None
    role = user.get("role") if isinstance(user, dict) else None

    # Defensive: middleware should always populate these for authenticated
    # requests, but if something upstream skipped state.user, treat it the
    # same as unauthenticated so the frontend doesn't render with a stale
    # identity.
    if not username or not role:
        return api_error(
            ErrorCode.AUTH_REQUIRED,
            "Authentication required",
            status_code=401,
            headers={"WWW-Authenticate": 'Bearer realm="Argus"'},
        )

    auth_enabled = bool(getattr(request.app.state, "auth_enabled", False))
    raw_method = getattr(request.state, "auth_method", None)
    if isinstance(raw_method, str) and raw_method:
        auth_method = raw_method
    else:
        auth_method = "disabled" if not auth_enabled else "session"

    # Look up display_name and bootstrap admin/admin password state off the
    # event loop (PBKDF2 verification is CPU-bound). Synthetic principals like
    # "system" (auth disabled) or "api" (X-API-Token) are not in the user
    # table, so display_name stays omitted while admin principals still learn
    # whether the default bootstrap admin/admin password remains unchanged.
    db = getattr(request.app.state, "db", None)
    display_name, requires_password_change = await asyncio.to_thread(
        _lookup_identity_details,
        db,
        username,
        role,
    )

    body: dict[str, object] = {
        "username": username,
        "role": role,
        "auth_enabled": auth_enabled,
        "auth_method": auth_method,
        "requires_password_change": requires_password_change,
    }
    if display_name:
        body["display_name"] = display_name

    return api_typed_success(body, MeResponse)
