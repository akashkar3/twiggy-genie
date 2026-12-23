"""Evaluation-token issuance and opaque bearer-token verification."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from twiggy_genie.db.models import AuthToken, User, UserProfile
from twiggy_genie.schemas.evaluation import EvaluationProfileInput


def hash_bearer_token(token: str) -> str:
    """Return the fixed-length SHA-256 digest used for database lookup."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_bearer_token() -> str:
    """Generate a high-entropy opaque token suitable for an Authorization header."""
    return secrets.token_urlsafe(32)


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Identity derived only from a verified bearer token."""

    user_id: UUID
    account_type: str


class EvaluationTokenService:
    """Create a fresh evaluation user/profile and token atomically."""

    def __init__(self, session: Session, token_ttl_minutes: int = 720) -> None:
        if type(token_ttl_minutes) is not int or token_ttl_minutes < 1:
            raise ValueError("token_ttl_minutes must be a positive integer")
        self.session = session
        self.token_ttl_minutes = token_ttl_minutes

    def create_token(self, profile: EvaluationProfileInput) -> str:
        """Persist a fresh account and return its raw token only after commit."""
        if not isinstance(profile, EvaluationProfileInput):
            raise TypeError("profile must be an EvaluationProfileInput")

        now = datetime.now(UTC)
        raw_token = generate_bearer_token()
        user = User(
            id=uuid4(),
            account_type="evaluation",
            username=f"eval_{uuid4().hex}",
            email=None,
            password_hash=None,
        )
        user.profile = UserProfile(
            user_id=user.id,
            address=profile.address.strip() if profile.address is not None else None,
            city=profile.city.strip(),
            diet=profile.diet,
            allergens=[allergen.strip() for allergen in profile.allergens],
            default_budget_rupees=profile.budget,
        )
        user.auth_tokens.append(
            AuthToken(
                id=uuid4(),
                token_hash=hash_bearer_token(raw_token),
                created_at=now,
                expires_at=now + timedelta(minutes=self.token_ttl_minutes),
            )
        )

        with self.session.begin():
            self.session.add(user)

        return raw_token


class BearerTokenAuthenticator:
    """Resolve an opaque bearer token to its owning account if still active."""

    def authenticate(self, session: Session, token: str) -> AuthenticatedPrincipal | None:
        """Return trusted account identity for a valid, unrevoked token."""
        if not isinstance(token, str) or not token:
            return None

        statement = (
            select(AuthToken, User)
            .join(User, User.id == AuthToken.user_id)
            .where(AuthToken.token_hash == hash_bearer_token(token))
        )
        result = session.execute(statement).one_or_none()
        if result is None:
            return None

        auth_token, user = result
        now = datetime.now(UTC)
        if auth_token.revoked_at is not None or auth_token.expires_at <= now:
            return None
        return AuthenticatedPrincipal(user_id=user.id, account_type=user.account_type)
