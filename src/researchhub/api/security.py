"""Passwords (scrypt with a random salt) and login tokens (only their hash is stored)."""
import hashlib
import hmac
import secrets
import time

SESSION_SECONDS = 7 * 24 * 3600
_N, _R, _P = 2**14, 8, 1


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}${hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P).hex()}"


def check_password(password: str, stored: str) -> bool:
    salt, _, expected = stored.partition("$")
    got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=_N, r=_R, p=_P).hex()
    return hmac.compare_digest(got, expected)


DUMMY = hash_password(secrets.token_hex(8))  # checked for unknown users, so timing does not reveal who exists


def new_token() -> tuple[str, str, int]:
    token = secrets.token_urlsafe(32)
    return token, token_hash(token), int(time.time()) + SESSION_SECONDS


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()
