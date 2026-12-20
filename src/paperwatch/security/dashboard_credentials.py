"""The dashboard's credentials: the operator token, signed sessions, and anti-forgery tokens.

* The operator token is 256 random bits, shown once. Only a salted SHA-256 of it is stored; a guess is compared in
  constant time. (A slow hash adds nothing against a 256-bit random secret.)
* A session is a cookie value `<expiry epoch>.<random nonce>.<HMAC-SHA256>` signed with a random session key that is
  stored beside the token hash. The server keeps no session state: replacing the session key (a new token, or
  `paperwatch dashboard sign-out-everywhere`) ends every session at once.
* The anti-forgery token of a session is an HMAC of its nonce, so it is fixed for the session and unknown to any
  page that cannot read the cookie.

Nothing here touches the network or a file.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass

TOKEN_BYTES = 32
SALT_BYTES = 16
SESSION_KEY_BYTES = 32
SESSION_NONCE_BYTES = 16
SESSION_COOKIE_PATTERN = re.compile(r"^(\d{1,12})\.([A-Za-z0-9_-]{16,64})\.([0-9a-f]{64})$")
MAXIMUM_TOKEN_CHARACTERS = 200


@dataclass(frozen=True)
class SessionClaims:
    expires_epoch: int
    nonce: str


def new_operator_token() -> str:
    return secrets.token_urlsafe(TOKEN_BYTES)


def new_salt() -> bytes:
    return secrets.token_bytes(SALT_BYTES)


def new_session_key() -> bytes:
    return secrets.token_bytes(SESSION_KEY_BYTES)


def hash_operator_token(token: str, salt: bytes) -> str:
    return hashlib.sha256(salt + token.encode("utf-8")).hexdigest()


def operator_token_matches(candidate_token: str, salt: bytes, stored_token_sha256: str) -> bool:
    """Constant-time comparison of the candidate's salted hash with the stored one."""
    if len(candidate_token) > MAXIMUM_TOKEN_CHARACTERS:
        return False
    return hmac.compare_digest(hash_operator_token(candidate_token, salt), stored_token_sha256)


def _signature(session_key: bytes, message: str) -> str:
    return hmac.new(session_key, message.encode("ascii"), hashlib.sha256).hexdigest()


def sign_new_session(session_key: bytes, expires_epoch: int) -> tuple[str, SessionClaims]:
    """(the cookie value, its claims) of a new session that ends at `expires_epoch`."""
    nonce = secrets.token_urlsafe(SESSION_NONCE_BYTES)
    message = f"{expires_epoch}.{nonce}"
    return f"{message}.{_signature(session_key, message)}", SessionClaims(expires_epoch, nonce)


def verify_session(session_key: bytes, cookie_value: str, now_epoch: float) -> SessionClaims | None:
    """The claims of a correctly signed session that has not expired, else None."""
    match = SESSION_COOKIE_PATTERN.match(cookie_value)
    if match is None:
        return None
    expires_text, nonce, signature = match.groups()
    if not hmac.compare_digest(_signature(session_key, f"{expires_text}.{nonce}"), signature):
        return None
    if int(expires_text) <= now_epoch:
        return None
    return SessionClaims(int(expires_text), nonce)


def derive_anti_forgery_token(key: bytes, subject: str) -> str:
    """A token bound to one session (or one signed-in identity) that only the server can compute."""
    return hmac.new(key, f"anti-forgery:{subject}".encode(), hashlib.sha256).hexdigest()


def anti_forgery_token_matches(candidate: str | None, expected: str) -> bool:
    return (
        candidate is not None
        and len(candidate) < MAXIMUM_TOKEN_CHARACTERS
        and hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))
    )
