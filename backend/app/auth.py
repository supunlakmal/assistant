"""Authentication (stateless JWT) and permission checks for API routes.

Design patterns:
- Dependency injection: routes declare `Depends(current_user)` or
  `Depends(require_permission(...))` (like guards in NestJS).
- Factory function: `require_permission` builds one dependency per permission.
"""
import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.config import JWT_ALGORITHM, JWT_EXPIRE_MINUTES, JWT_SECRET
from app.logging_config import user_var
from app.rbac import ROLE_PERMISSIONS, Permission, Role, has_permission
from app.users import USERS, UserRecord, authenticate

log = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])
_bearer = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    email: str
    password: str


class User(BaseModel):
    email: str
    name: str
    role: Role

    @classmethod
    def from_record(cls, record: UserRecord) -> "User":
        return cls(email=record.email, name=record.name, role=record.role)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int  # seconds
    user: User


class PermissionsResponse(BaseModel):
    role: Role
    permissions: list[Permission]


def create_access_token(user: UserRecord) -> str:
    now = datetime.now(timezone.utc)
    claims = {
        "sub": user.email,
        "name": user.name,
        "role": user.role.value,  # informational for clients; the server re-reads it
        "iat": now,
        "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(claims, JWT_SECRET, algorithm=JWT_ALGORITHM)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}
    )


async def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> User:
    """FastAPI dependency: validate the bearer JWT and return its user.

    The role comes from the user store, not the token, so a role change takes
    effect immediately and a tampered `role` claim can never grant access.
    """
    if creds is None:
        raise _unauthorized("Not authenticated")
    try:
        claims = jwt.decode(
            creds.credentials,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],  # pin the algorithm; never trust the header
            options={"require": ["sub", "exp"]},
        )
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Token expired")
    except jwt.InvalidTokenError:
        raise _unauthorized("Invalid token")

    record = USERS.get(claims["sub"])
    if record is None:  # user removed after the token was issued
        raise _unauthorized("Unknown user")
    user_var.set(record.email)
    return User.from_record(record)


def require_permission(permission: Permission) -> Callable[..., Awaitable[User]]:
    """Dependency factory: `Depends(require_permission(Permission.CHAT))`."""

    async def dependency(user: User = Depends(current_user)) -> User:
        if not has_permission(user.role, permission):
            log.warning(
                "permission_denied",
                extra={"role": user.role.value, "permission": permission.value},
            )
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                f"Role '{user.role.value}' lacks permission '{permission.value}'",
            )
        return user

    return dependency


@router.post("/login", response_model=LoginResponse)
async def login(body: LoginRequest) -> LoginResponse:
    # PBKDF2 is deliberately slow CPU work; run it in a thread so it doesn't
    # block the event loop (and every other in-flight request) while hashing.
    record = await asyncio.to_thread(authenticate, body.email, body.password)
    if record is None:
        # Log the attempted email (never the password) for the audit trail.
        log.warning("login_failed", extra={"email": body.email.strip().lower()[:254]})
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")
    log.info("login_succeeded", extra={"email": record.email, "role": record.role.value})
    return LoginResponse(
        access_token=create_access_token(record),
        expires_in=JWT_EXPIRE_MINUTES * 60,
        user=User.from_record(record),
    )


@router.get("/me", response_model=User)
async def me(user: User = Depends(current_user)) -> User:
    return user


@router.get("/permissions", response_model=PermissionsResponse)
async def permissions(user: User = Depends(current_user)) -> PermissionsResponse:
    return PermissionsResponse(
        role=user.role,
        permissions=sorted(ROLE_PERMISSIONS[user.role], key=lambda p: p.value),
    )
