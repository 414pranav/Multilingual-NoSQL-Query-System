"""Password verification and signed bearer-session authentication."""

import secrets
import time
from typing import Dict, Optional

import bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from itsdangerous import BadSignature, SignatureExpired, TimestampSigner

from .config import settings


bearer_scheme = HTTPBearer(auto_error=False)
signer = TimestampSigner(settings.session_secret or secrets.token_hex(32))
active_tokens: Dict[str, Dict[str, str]] = {}


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def authenticate(username: str, password: str) -> bool:
    """Authenticate username/password using bcrypt against configured env credentials."""
    if not settings.admin_password:
        return False
    if not secrets.compare_digest(username, settings.admin_username):
        return False
    password_hash = getattr(authenticate, "_password_hash", None)
    cached_for = getattr(authenticate, "_cached_password", None)
    if password_hash is None or cached_for != settings.admin_password:
        password_hash = hash_password(settings.admin_password)
        setattr(authenticate, "_password_hash", password_hash)
        setattr(authenticate, "_cached_password", settings.admin_password)
    return verify_password(password, password_hash)


def create_token(username: str) -> str:
    """Issue a new signed bearer token for the authenticated user."""
    token = secrets.token_urlsafe(32)
    active_tokens[token] = {"username": username, "created_at": str(time.time())}
    return signer.sign(token).decode("utf-8")


def revoke_token(token: str) -> None:
    """Revoke an active bearer token."""
    active_tokens.pop(token, None)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Dict[str, str]:
    """FastAPI dependency enforcing a valid, non-expired bearer session."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    try:
        raw = signer.unsign(
            credentials.credentials,
            max_age=settings.session_ttl_seconds,
        ).decode("utf-8")
    except (BadSignature, SignatureExpired):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session",
        )
    session = active_tokens.get(raw)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session",
        )
    return session
