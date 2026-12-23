"""SQLAlchemy models for users, profiles, and bearer-token sessions."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from twiggy_genie.db.base import Base

_JSON_ARRAY = JSON().with_variant(JSONB(), "postgresql")


class User(Base):
    """An evaluation or normal account; evaluation accounts cannot password-login."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("account_type IN ('evaluation', 'normal')", name="ck_users_account_type"),
        CheckConstraint(
            "(account_type = 'evaluation' AND password_hash IS NULL) OR "
            "(account_type = 'normal' AND password_hash IS NOT NULL)",
            name="ck_users_password_matches_account_type",
        ),
        CheckConstraint(
            "(account_type = 'evaluation' AND username IS NOT NULL) OR "
            "(account_type = 'normal' AND (username IS NOT NULL OR email IS NOT NULL))",
            name="ck_users_login_identity",
        ),
        Index("uq_users_username", "username", unique=True),
        Index("uq_users_email", "email", unique=True),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    account_type: Mapped[str] = mapped_column(String(16), nullable=False)
    username: Mapped[str | None] = mapped_column(String(128), nullable=True)
    email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    password_hash: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    profile: Mapped[UserProfile | None] = relationship(
        back_populates="user", cascade="all, delete-orphan", uselist=False
    )
    auth_tokens: Mapped[list[AuthToken]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class UserProfile(Base):
    """Validated preferences and delivery details associated with one user."""

    __tablename__ = "user_profiles"
    __table_args__ = (
        CheckConstraint(
            "diet IN ('veg', 'nonveg', 'jain', 'eggetarian')", name="ck_user_profiles_diet"
        ),
        CheckConstraint("length(trim(city)) > 0", name="ck_user_profiles_city_nonempty"),
        CheckConstraint(
            "jsonb_typeof(allergens) = 'array'", name="ck_user_profiles_allergens_array"
        ),
        CheckConstraint(
            "default_budget_rupees IS NULL OR default_budget_rupees >= 0",
            name="ck_user_profiles_budget_nonnegative",
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    address: Mapped[str | None] = mapped_column(String(500), nullable=True)
    city: Mapped[str] = mapped_column(String(128), nullable=False)
    diet: Mapped[str] = mapped_column(String(16), nullable=False)
    allergens: Mapped[list[str]] = mapped_column(
        _JSON_ARRAY,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    default_budget_rupees: Mapped[int | None] = mapped_column(Integer, nullable=True)

    user: Mapped[User] = relationship(back_populates="profile")


class AuthToken(Base):
    """A revocable bearer-token session storing only a SHA-256 token digest."""

    __tablename__ = "auth_tokens"
    __table_args__ = (
        CheckConstraint("length(token_hash) = 64", name="ck_auth_tokens_hash_length"),
        CheckConstraint("expires_at > created_at", name="ck_auth_tokens_expiry_after_create"),
        CheckConstraint(
            "revoked_at IS NULL OR revoked_at >= created_at",
            name="ck_auth_tokens_revocation_after_create",
        ),
        Index("uq_auth_tokens_hash", "token_hash", unique=True),
        Index("ix_auth_tokens_user_id", "user_id"),
        Index("ix_auth_tokens_expires_at", "expires_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped[User] = relationship(back_populates="auth_tokens")
