"""Hard-coded demo users (assignment "Option A") and password hashing.

Only salted PBKDF2 hashes are stored, so no plaintext password is in the
public repo. To add a user, generate a salt + hash with
`python scripts/hash_password.py` and add an entry below.
Demo credentials are listed in the root README.
"""
import hashlib
import hmac
import os
from dataclasses import dataclass

from app.rbac import Role

PBKDF2_ITERATIONS = 600_000


@dataclass(frozen=True)
class UserRecord:
    email: str
    name: str
    role: Role
    salt: bytes
    password_hash: bytes


def hash_password(password: str, salt: bytes | None = None) -> tuple[bytes, bytes]:
    """Return (salt, hash). A random 16-byte salt is generated if none is given."""
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return salt, digest


def _user(email: str, name: str, role: Role, salt_hex: str, hash_hex: str) -> UserRecord:
    return UserRecord(email, name, role, bytes.fromhex(salt_hex), bytes.fromhex(hash_hex))


# Keyed by lower-case email.
USERS: dict[str, UserRecord] = {
    u.email: u
    for u in [
        _user(
            "admin@assistant.example", "Ada Admin", Role.ADMIN,
            "d40c4fd2f19ecb4a747c3601ceb810bc",
            "30a86309e2adee249004b81938c167961b8a7fcf5f3ae9f347c5ac4a8a054d6f",
        ),
        _user(
            "analyst@assistant.example", "Andy Analyst", Role.ANALYST,
            "e0b92efb1b0e0357471292c16478cb9d",
            "d44986201d7355eda3690d2f3f8ccff0a3c2e30444f595d493450066ddcf40ac",
        ),
        _user(
            "viewer@assistant.example", "Vera Viewer", Role.VIEWER,
            "b471508f63ff0b494cfbc45c714184e8",
            "94dd4de59a4d58f708741d01a8ad08f0b7c937e39cb59f640004f24963b8b38f",
        ),
    ]
}


def authenticate(email: str, password: str) -> UserRecord | None:
    """Return the user if the credentials are valid, else None."""
    user = USERS.get(email.strip().lower())
    if user is None:
        return None
    _, candidate = hash_password(password, user.salt)
    return user if hmac.compare_digest(candidate, user.password_hash) else None
