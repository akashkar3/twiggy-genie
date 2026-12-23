"""Offline tests for strict evaluation-profile validation and ORM metadata."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from sqlalchemy import CheckConstraint
from sqlalchemy.dialects.postgresql import JSONB, dialect

from twiggy_genie.db.config import (
    DatabaseConfigurationError,
    DatabaseSettings,
    get_auth_token_ttl_minutes,
)
from twiggy_genie.db.models import AuthToken, User, UserProfile
from twiggy_genie.schemas.evaluation import EvaluationProfileInput, EvaluationTokenRequest


def valid_profile(**overrides: object) -> dict[str, object]:
    profile: dict[str, object] = {
        "diet": "veg",
        "allergens": [],
        "city": "Chennai",
        "budget": 500,
    }
    profile.update(overrides)
    return profile


@pytest.mark.parametrize("diet", ["veg", "nonveg", "jain", "eggetarian"])
def test_evaluation_profile_accepts_allowed_diets(diet: str) -> None:
    profile = EvaluationProfileInput.model_validate(valid_profile(diet=diet))
    assert profile.diet == diet


def test_budget_and_address_are_optional() -> None:
    profile = EvaluationProfileInput.model_validate(
        {"diet": "veg", "allergens": [], "city": "Chennai"}
    )
    assert profile.budget is None
    assert profile.address is None


@pytest.mark.parametrize(
    "payload",
    [
        {"diet": "jain", "allergens": [], "budget": 500},
        {"diet": "jain", "allergens": [], "city": "  "},
        {"diet": "gluten-free", "allergens": [], "city": "Chennai"},
        {"diet": "veg", "allergens": "peanut", "city": "Chennai"},
        {"diet": "veg", "allergens": [1], "city": "Chennai"},
        {"diet": "veg", "allergens": [], "city": "Chennai", "budget": True},
        {"diet": "veg", "allergens": [], "city": "Chennai", "budget": -1},
        {"diet": "veg", "allergens": [], "city": "Chennai", "unexpected": True},
    ],
)
def test_evaluation_profile_rejects_invalid_values(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EvaluationProfileInput.model_validate(payload)


def test_request_rejects_unknown_top_level_fields() -> None:
    with pytest.raises(ValidationError):
        EvaluationTokenRequest.model_validate(
            {"profile": valid_profile(), "user_id": "caller-controlled"}
        )


def test_models_have_required_database_constraints_and_indexes() -> None:
    user_checks = {
        constraint.name
        for constraint in User.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }
    profile_checks = {
        constraint.name
        for constraint in UserProfile.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }
    token_checks = {
        constraint.name
        for constraint in AuthToken.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert "ck_users_password_matches_account_type" in user_checks
    assert "ck_users_account_type" in user_checks
    assert "ck_user_profiles_diet" in profile_checks
    assert "ck_user_profiles_budget_nonnegative" in profile_checks
    assert "ck_user_profiles_allergens_array" in profile_checks
    assert "ck_auth_tokens_expiry_after_create" in token_checks
    assert {index.name for index in User.__table__.indexes} == {
        "uq_users_username",
        "uq_users_email",
    }
    assert "uq_auth_tokens_hash" in {index.name for index in AuthToken.__table__.indexes}
    assert User.__table__.c.created_at.type.timezone is True
    assert AuthToken.__table__.c.expires_at.type.timezone is True
    assert isinstance(UserProfile.__table__.c.allergens.type.dialect_impl(dialect()), JSONB)


def test_database_settings_require_postgresql_and_read_ttl_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://test:test@localhost/twiggy_test")
    monkeypatch.setenv("AUTH_TOKEN_TTL_MINUTES", "90")

    settings = DatabaseSettings.from_environment()

    assert settings.auth_token_ttl_minutes == 90
    assert settings.database_url.endswith("/twiggy_test")
    assert get_auth_token_ttl_minutes() == 90

    monkeypatch.setenv("DATABASE_URL", "sqlite:///not-allowed.db")
    with pytest.raises(DatabaseConfigurationError, match=r"postgresql\+psycopg"):
        DatabaseSettings.from_environment()


def test_token_ttl_defaults_to_twelve_hours(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTH_TOKEN_TTL_MINUTES", raising=False)
    assert get_auth_token_ttl_minutes() == 720


def test_migration_has_initial_revision_and_expected_tables() -> None:
    from pathlib import Path

    from alembic.config import Config
    from alembic.script import ScriptDirectory

    project_root = Path(__file__).resolve().parents[2]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "alembic"))
    migration = ScriptDirectory.from_config(config).get_revision("0001_users_profiles_auth_tokens")

    assert migration is not None
    assert migration.down_revision is None
    source = (project_root / "alembic" / "versions" / f"{migration.revision}.py").read_text(
        encoding="utf-8"
    )
    assert '"users"' in source
    assert '"user_profiles"' in source
    assert '"auth_tokens"' in source
