"""Database and bearer-token settings, independent of OpenAI configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


class DatabaseConfigurationError(RuntimeError):
    """Raised when PostgreSQL settings are missing or invalid."""


@dataclass(frozen=True)
class DatabaseSettings:
    """Runtime settings needed by the M1 database and token services."""

    database_url: str
    auth_token_ttl_minutes: int = 720

    @classmethod
    def from_environment(cls) -> DatabaseSettings:
        """Read settings without loading or displaying environment-file contents."""
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise DatabaseConfigurationError("DATABASE_URL is required for the M1 API.")

        try:
            parsed_url = make_url(database_url)
        except ArgumentError as exc:
            raise DatabaseConfigurationError("DATABASE_URL is invalid.") from exc
        if parsed_url.drivername != "postgresql+psycopg":
            raise DatabaseConfigurationError(
                "DATABASE_URL must use the postgresql+psycopg SQLAlchemy driver."
            )

        return cls(
            database_url=database_url,
            auth_token_ttl_minutes=get_auth_token_ttl_minutes(),
        )


def get_auth_token_ttl_minutes() -> int:
    """Read token lifetime without requiring database or OpenAI configuration."""
    raw_ttl = os.getenv("AUTH_TOKEN_TTL_MINUTES", "720")
    try:
        ttl = int(raw_ttl)
    except ValueError as exc:
        raise DatabaseConfigurationError(
            "AUTH_TOKEN_TTL_MINUTES must be a positive integer."
        ) from exc
    if ttl < 1:
        raise DatabaseConfigurationError("AUTH_TOKEN_TTL_MINUTES must be a positive integer.")
    return ttl
