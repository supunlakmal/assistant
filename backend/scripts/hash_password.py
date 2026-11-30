"""Print a salt and PBKDF2 hash for a password, for adding users to app/users.py.

Usage (from backend/):  python scripts/hash_password.py
"""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.users import hash_password  # noqa: E402

if __name__ == "__main__":
    password = sys.argv[1] if len(sys.argv) > 1 else getpass.getpass("Password: ")
    salt, digest = hash_password(password)
    print(f'salt_hex = "{salt.hex()}"')
    print(f'hash_hex = "{digest.hex()}"')
