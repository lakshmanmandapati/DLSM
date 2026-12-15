"""Handles everything to do with proving who you are."""
import datetime
import uuid
from typing import Optional

import jwt  # PyJWT
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    status,
)
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.api import deps
from app.core import security
from app.core.config import settings
from app.models import RefreshToken
from app.models import Organization
from app.models import User
from app.schemas import LogoutRequest, Token, TokenPayload, TokenRefreshRequest
from app.schemas import UserCreate, UserOut
from app.services import audit, sessions

router = APIRouter()


def enforce_password_policy(password: str) -> None:
    """Refuse a weak password with every problem listed in one message."""
    problems = security.password_problems(password)
    if problems:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=" ".join(problems),
        )


@router.post(
    "/signup",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(deps.rate_limit_by_ip("signup"))],
)
async def signup(
    user_in: UserCreate,
    request: Request,
    db: AsyncSession = Depends(deps.get_db),
):
    """Create the one username and password account for this installation."""
    if user_in.password != user_in.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match.")
    enforce_password_policy(user_in.password)
    if db.get_bind().dialect.name == "postgresql":
        # There is no user row to lock while the installation is empty.
        await db.execute(text("LOCK TABLE users IN SHARE ROW EXCLUSIVE MODE"))
    if await sessions.primary_user(db) is not None:
        raise HTTPException(status_code=403, detail="This installation already has its single account.")
    organization = Organization(name=f"{user_in.username}'s organization")
    db.add(organization)
    await db.flush()
    user = User(
        username=user_in.username,
        hashed_password=security.get_password_hash(user_in.password),
        org_id=organization.id,
        is_active=True,
    )
    db.add(user)
    await audit.record(db, "user.signup", org_id=organization.id, user_id=user.id, request=request)
    await db.commit()
    await db.refresh(user)
    return user

@router.post(
    "/login",
    response_model=Token,
    dependencies=[Depends(deps.rate_limit_by_ip("login"))],
)
async def login(
    request: Request,
    db: AsyncSession = Depends(deps.get_db),
    form_data: OAuth2PasswordRequestForm = Depends(),
):
    """Verify credentials and issue an access + refresh token pair."""
    result = await db.execute(
        select(User).where(func.lower(User.username) == form_data.username.strip().lower())
    )
    user = result.scalar_one_or_none()
    primary = await sessions.primary_user(db)
    if user is not None and (primary is None or user.id != primary.id):
        user = None

    password_ok = security.verify_password(
        form_data.password, user.hashed_password if user else _dummy_hash()
    )

    if user is None or not password_ok:
        if user is not None:
            await audit.record(
                db, "user.login_failed", org_id=user.org_id, user_id=user.id, request=request,
            )
            await db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This account has been deactivated.",
        )

    tokens = await sessions.issue_token_pair(db, user)
    await audit.record(db, "user.login", org_id=user.org_id, user_id=user.id, request=request)
    await db.commit()
    return tokens


_DUMMY_HASH: Optional[str] = None


def _dummy_hash() -> str:
    """A bcrypt hash of a random secret, computed once on first use (not at"""
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = security.get_password_hash(uuid.uuid4().hex)
    return _DUMMY_HASH


@router.post("/refresh", response_model=Token)
async def refresh_token(
    payload: TokenRefreshRequest,
    db: AsyncSession = Depends(deps.get_db),
):
    """Exchange a valid refresh token for a fresh access + refresh pair."""
    invalid = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired refresh token.",
    )
    try:
        token_data = jwt.decode(
            payload.refresh_token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM]
        )
        refresh_payload = TokenPayload(**token_data)
    except (jwt.InvalidTokenError, ValueError):
        raise invalid from None

    if refresh_payload.type != "refresh":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provided token is not a refresh token.",
        )

    stored = await sessions.find_refresh_token(db, payload.refresh_token)
    if stored is None or sessions.is_expired(stored.expires_at):
        raise invalid

    if stored.revoked_at is not None:
        await sessions.revoke_family(db, stored.family_id)
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="This session has ended. Please sign in again.",
        )

    user = await db.get(User, stored.user_id)
    primary = await sessions.primary_user(db)
    if not user or primary is None or user.id != primary.id:
        raise invalid
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User is deactivated.",
        )

    claimed = await db.execute(
        update(RefreshToken)
        .where(RefreshToken.id == stored.id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=sessions.utcnow())
        .execution_options(synchronize_session=False)
    )
    if claimed.rowcount != 1:
        await sessions.revoke_family(db, stored.family_id)
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="This session has ended. Please sign in again.",
        )
    tokens = await sessions.issue_token_pair(db, user, family_id=stored.family_id)
    await db.commit()
    return tokens


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    request: Request,
    body: Optional[LogoutRequest] = None,
    token: Optional[str] = Depends(deps.reusable_oauth2),
    db: AsyncSession = Depends(deps.get_db),
):
    """Sign out, server side."""
    user_id = None

    if token:
        try:
            access = deps.decode_access_token(token)
        except HTTPException:
            access = None
        if access is not None:
            expires_at = (
                datetime.datetime.fromtimestamp(access.exp, datetime.timezone.utc)
                if access.exp
                else None
            )
            await sessions.deny_access_token(db, access.jti, expires_at)
            user_id = access.sub

    if body is not None and body.refresh_token:
        stored = await sessions.find_refresh_token(db, body.refresh_token)
        if stored is not None and (user_id is None or str(stored.user_id) == user_id):
            await sessions.revoke_family(db, stored.family_id)
            user_id = str(stored.user_id)

    if user_id is not None:
        parsed = _as_uuid(user_id)
        user = await db.get(User, parsed) if parsed else None
        if user is not None:
            await audit.record(db, "user.logout", org_id=user.org_id, user_id=user.id, request=request)

    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _as_uuid(value: str) -> Optional[uuid.UUID]:
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


