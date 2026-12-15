"""file decides which ones are still ALIVE, using three tables."""
import datetime
import uuid
from typing import Optional

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import security
from app.core.config import settings
from app.models import RefreshToken
from app.models import RevokedToken
from app.models import User


def utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def as_aware(value: Optional[datetime.datetime]) -> Optional[datetime.datetime]:
    """Attach UTC to a naive datetime; leave an aware one alone."""
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=datetime.timezone.utc)


def is_expired(value: Optional[datetime.datetime]) -> bool:
    """Has this moment passed? A missing expiry never expires."""
    return value is not None and as_aware(value) <= utcnow()


async def primary_user(db: AsyncSession) -> Optional[User]:
    """Return the first account, which owns this single-user installation."""
    result = await db.execute(
        select(User).order_by(User.created_at.asc(), User.id.asc()).limit(1)
    )
    return result.scalar_one_or_none()


async def issue_token_pair(
    db: AsyncSession, user: User, family_id: Optional[uuid.UUID] = None
) -> dict:
    """Mint an access token and a refresh token, and record the refresh token."""
    access_token = security.create_access_token(
        subject=user.id,
        additional_claims={"org_id": str(user.org_id)},
    )
    refresh_token = security.create_refresh_token(subject=user.id)

    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=security.hash_token(refresh_token),
            family_id=family_id or uuid.uuid4(),
            expires_at=utcnow() + datetime.timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS),
        )
    )

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
    }


async def find_refresh_token(db: AsyncSession, token: str) -> Optional[RefreshToken]:
    """The stored row for a presented refresh token, or None."""
    result = await db.execute(
        select(RefreshToken).where(RefreshToken.token_hash == security.hash_token(token))
    )
    return result.scalar_one_or_none()


async def revoke_family(db: AsyncSession, family_id: uuid.UUID) -> None:
    """Revoke every still-live token descended from one sign-in."""
    await db.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=utcnow())
    )


async def revoke_all_sessions(db: AsyncSession, user_id: uuid.UUID) -> None:
    """Sign a user out everywhere: revoke all their refresh tokens."""
    await db.execute(
        update(RefreshToken)
        .where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=utcnow())
    )


async def deny_access_token(
    db: AsyncSession, jti: Optional[str], expires_at: Optional[datetime.datetime]
) -> None:
    """Put an access token's jti on the denylist until it would have expired."""
    if not jti:
        return
    await db.execute(delete(RevokedToken).where(RevokedToken.expires_at < utcnow()))
    if await db.get(RevokedToken, jti) is None:
        db.add(
            RevokedToken(
                jti=jti,
                expires_at=expires_at
                or utcnow() + datetime.timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES),
            )
        )


async def is_access_token_revoked(db: AsyncSession, jti: Optional[str]) -> bool:
    if not jti:
        return False
    return await db.get(RevokedToken, jti) is not None


