"""Password and bearer-session helpers for the document API."""

import hashlib
import os
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, joinedload

from document_agent.db.db_models import UserModel, UserSessionModel


_USERNAME_PATTERN = re.compile(r"^[a-z0-9._-]{3,64}$")
_PASSWORD_HASHER = PasswordHasher()


class AuthenticationStoreError(RuntimeError):
    """Raised when authentication data cannot be read or written."""


class UsernameUnavailableError(ValueError):
    """Raised when a normalized username is already registered."""


class SessionConfigurationError(RuntimeError):
    """Raised when the session expiration setting is invalid."""


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    user: UserModel
    session: UserSessionModel


@dataclass(frozen=True)
class LoginSession:
    user: UserModel
    access_token: str
    expires_at: datetime


def normalize_username(username: str) -> str:
    normalized = username.strip().lower()
    if not _USERNAME_PATTERN.fullmatch(normalized):
        raise ValueError(
            "Username must be 3-64 characters using letters, numbers, '.', '_' or '-'."
        )
    return normalized


def hash_password(password: str) -> str:
    """Hash a password with Argon2id; callers must never persist the input."""
    return _PASSWORD_HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _PASSWORD_HASHER.verify(password_hash, password)
    except (InvalidHashError, VerificationError):
        return False


@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    return hash_password(secrets.token_urlsafe(32))


def _session_lifetime() -> timedelta:
    raw_minutes = os.getenv("DOCUMENT_SESSION_TTL_MINUTES", "60")
    try:
        minutes = int(raw_minutes)
    except ValueError as error:
        raise SessionConfigurationError(
            "DOCUMENT_SESSION_TTL_MINUTES must be a positive integer."
        ) from error
    if not 1 <= minutes <= 1440:
        raise SessionConfigurationError(
            "DOCUMENT_SESSION_TTL_MINUTES must be between 1 and 1440."
        )
    return timedelta(minutes=minutes)


def register_user(
    session: Session,
    username: str,
    password: str,
) -> UserModel:
    normalized_username = normalize_username(username)
    user = UserModel(
        username=normalized_username,
        password_hash=hash_password(password),
    )
    try:
        session.add(user)
        session.commit()
        session.refresh(user)
        return user
    except IntegrityError as error:
        session.rollback()
        diagnostic = getattr(error.orig, "diag", None)
        if getattr(diagnostic, "constraint_name", None) == "uq_users_username":
            raise UsernameUnavailableError("Username is unavailable.") from error
        raise AuthenticationStoreError("Could not register the account.") from error
    except SQLAlchemyError as error:
        session.rollback()
        raise AuthenticationStoreError("Could not register the account.") from error


def _create_login_session(
    session: Session,
    user: UserModel,
) -> LoginSession:
    access_token = secrets.token_urlsafe(32)
    created_at = datetime.now(timezone.utc)
    expires_at = created_at + _session_lifetime()
    auth_session = UserSessionModel(
        user_id=user.id,
        token_hash=hashlib.sha256(access_token.encode("utf-8")).hexdigest(),
        created_at=created_at,
        expires_at=expires_at,
    )
    try:
        session.add(auth_session)
        session.commit()
    except SQLAlchemyError as error:
        session.rollback()
        raise AuthenticationStoreError("Could not create an account session.") from error
    return LoginSession(user, access_token, expires_at)


def login_user(
    session: Session,
    username: str,
    password: str,
) -> LoginSession | None:
    normalized_username = normalize_username(username)
    try:
        user = session.scalar(
            select(UserModel).where(UserModel.username == normalized_username)
        )
        if user is None:
            verify_password(_dummy_password_hash(), password)
            return None
        if not verify_password(user.password_hash, password):
            return None
        return _create_login_session(session, user)
    except SQLAlchemyError as error:
        session.rollback()
        raise AuthenticationStoreError("Could not authenticate the account.") from error


def authenticate_token(
    session: Session,
    access_token: str,
) -> AuthenticatedPrincipal | None:
    token_hash = hashlib.sha256(access_token.encode("utf-8")).hexdigest()
    try:
        auth_session = session.scalar(
            select(UserSessionModel)
            .options(joinedload(UserSessionModel.user))
            .where(UserSessionModel.token_hash == token_hash)
        )
    except SQLAlchemyError as error:
        raise AuthenticationStoreError("Could not validate the account session.") from error

    now = datetime.now(timezone.utc)
    if (
        auth_session is None
        or auth_session.revoked_at is not None
        or auth_session.expires_at <= now
    ):
        return None
    return AuthenticatedPrincipal(auth_session.user, auth_session)


def revoke_session(
    session: Session,
    principal: AuthenticatedPrincipal,
) -> None:
    if principal.session.revoked_at is not None:
        return
    principal.session.revoked_at = datetime.now(timezone.utc)
    try:
        session.commit()
    except SQLAlchemyError as error:
        session.rollback()
        raise AuthenticationStoreError("Could not revoke the account session.") from error
