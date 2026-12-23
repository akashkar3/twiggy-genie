"""SQLAlchemy declarative base for persistent Twiggy Genie data."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class shared by SQLAlchemy ORM models and Alembic metadata."""
