"""Authentication: one hard-coded user, stateless JWT access tokens."""
import hashlib
import hmac
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.config import JWT_ALGORITHM, JWT_EXPIRE_MINUTES, JWT_SECRET

# Hard-coded user. Only a salted PBKDF2 hash of the password is stored,
# so the plaintext never ends up in the (public) repo.
_PBKDF2_ITERATIONS = 600_000
USERS = {
    "supunlakmal61@gmail.com": {
        "name": "supun",
        "salt": bytes.fromhex("9eb9e810047bcdfa04e24b532d4f3492"),
        "password_hash": bytes.fromhex(
            "76d700782d92ae35e5b5250fe47bb50c7396827d5ecd017182004068ac3f7e38"
        ),
    }
}

router = APIRouter(prefix="/auth", tags=["auth"])
_bearer = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    email: str
    password: str


class User(BaseModel):
    email: str
    name: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int  # seconds
    user: User


def _verify_password(email: str, password: str) -> bool:
    user = USERS.get(email)
    if user is None:
        return False
    candidate = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), user["salt"], _PBKDF2_ITERATIONS
    )
    return hmac.compare_digest(candidate, user["password_hash"])


def create_access_token(email: str) -> str:
    now = datetime.now(timezone.utc)
    claims = {
        "sub": email,
        "name": USERS[email]["name"],
        "iat": now,
        "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(claims, JWT_SECRET, algorithm=JWT_ALGORITHM)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}
    )


def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> User:
    """FastAPI dependency: validate the bearer JWT and return its user."""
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

    email = claims["sub"]
    if email not in USERS:  # user removed after the token was issued
        raise _unauthorized("Unknown user")
    return User(email=email, name=USERS[email]["name"])


@router.post("/login", response_model=LoginResponse)
async def login(body: LoginRequest) -> LoginResponse:
    email = body.email.strip().lower()
    if not _verify_password(email, body.password):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")
    return LoginResponse(
        access_token=create_access_token(email),
        expires_in=JWT_EXPIRE_MINUTES * 60,
        user=User(email=email, name=USERS[email]["name"]),
    )


@router.get("/me", response_model=User)
async def me(user: User = Depends(current_user)) -> User:
    return user
