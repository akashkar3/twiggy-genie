"""Lazy SQLAlchemy engine and request-scoped session configuration."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from twiggy_genie.db.config import DatabaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create a PostgreSQL engine lazily; never fall back to another database."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    settings = DatabaseSettings.from_environment()
    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        hide_parameters=True,
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return the process-wide factory; sessions themselves remain request-scoped."""
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def get_db_session() -> Iterator[Session]:
    """Yield one SQLAlchemy session and always close it after the request."""
    with get_session_factory()() as session:
        yield session
