"""PostgreSQL-only tests for evaluation-token creation and authentication."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from twiggy_genie.api.app import app
from twiggy_genie.api.dependencies import get_db_session
from twiggy_genie.application.auth import (
    AuthenticatedPrincipal,
    BearerTokenAuthenticator,
    EvaluationTokenService,
)
from twiggy_genie.db.base import Base
from twiggy_genie.db.models import AuthToken, User, UserProfile
from twiggy_genie.schemas.evaluation import EvaluationProfileInput


@pytest.fixture(scope="module")
def postgres_session_factory() -> Iterator[sessionmaker[Session]]:
    """Use only an explicitly named, isolated PostgreSQL test database."""
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set TEST_DATABASE_URL to a dedicated disposable PostgreSQL test database.")

    url = make_url(database_url)
    if (
        url.drivername != "postgresql+psycopg"
        or not url.database
        or not url.database.lower().startswith(("test_", "twiggy_test"))
    ):
        pytest.fail(
            "TEST_DATABASE_URL must use psycopg and name a dedicated test_ or twiggy_test database."
        )

    schema_name = f"twiggy_test_{uuid4().hex}"
    admin_engine = create_engine(database_url, pool_pre_ping=True, hide_parameters=True)
    engine = None
    try:
        with admin_engine.begin() as connection:
            connection.exec_driver_sql(f'CREATE SCHEMA "{schema_name}"')

        engine = create_engine(
            database_url,
            pool_pre_ping=True,
            hide_parameters=True,
            connect_args={"options": f"-csearch_path={schema_name}"},
        )
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine, expire_on_commit=False)
        yield factory
    finally:
        try:
            if engine is not None:
                engine.dispose()
        finally:
            try:
                with admin_engine.begin() as connection:
                    connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE')
            finally:
                admin_engine.dispose()


@pytest.fixture
def db_session(postgres_session_factory: sessionmaker[Session]) -> Iterator[Session]:
    with postgres_session_factory() as session:
        yield session


@pytest.fixture
def api_client(postgres_session_factory: sessionmaker[Session]) -> Iterator[TestClient]:
    def override_session() -> Iterator[Session]:
        with postgres_session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = override_session
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_db_session, None)


def request_payload(**profile_overrides: object) -> dict[str, object]:
    profile: dict[str, object] = {"diet": "veg", "allergens": [], "city": "Chennai"}
    profile.update(profile_overrides)
    return {"profile": profile}


def test_profile_rejects_city_longer_than_database_limit() -> None:
    with pytest.raises(ValidationError):
        EvaluationProfileInput.model_validate({"diet": "veg", "allergens": [], "city": "C" * 129})


def test_profile_rejects_whitespace_only_address() -> None:
    with pytest.raises(ValidationError):
        EvaluationProfileInput.model_validate(
            {"diet": "veg", "allergens": [], "city": "Chennai", "address": "   "}
        )


def test_profile_accepts_nonempty_optional_address() -> None:
    profile = EvaluationProfileInput.model_validate(
        {"diet": "veg", "allergens": [], "city": "Chennai", "address": "21 Sample Road"}
    )
    assert profile.address == "21 Sample Road"


def test_repeated_requests_create_fresh_users_and_tokens(
    api_client: TestClient,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTH_TOKEN_TTL_MINUTES", "720")
    first = api_client.post(
        "/api/eval/token", json=request_payload(budget=500, address="21 Sample Road")
    )
    second = api_client.post("/api/eval/token", json=request_payload())

    assert first.status_code == second.status_code == 200
    assert set(first.json()) == {"token"}
    first_token = first.json()["token"]
    second_token = second.json()["token"]
    assert first_token != second_token

    first_hash = sha256(first_token.encode()).hexdigest()
    second_hash = sha256(second_token.encode()).hexdigest()
    first_record = db_session.scalar(select(AuthToken).where(AuthToken.token_hash == first_hash))
    second_record = db_session.scalar(select(AuthToken).where(AuthToken.token_hash == second_hash))
    assert first_record is not None and second_record is not None
    assert first_record.user_id != second_record.user_id
    assert (first_record.expires_at - first_record.created_at).total_seconds() == 12 * 60 * 60
    assert db_session.get(User, first_record.user_id).account_type == "evaluation"
    assert db_session.get(User, first_record.user_id).password_hash is None
    assert db_session.get(UserProfile, first_record.user_id).default_budget_rupees == 500
    assert db_session.get(UserProfile, first_record.user_id).address == "21 Sample Road"
    assert db_session.get(UserProfile, second_record.user_id).default_budget_rupees is None
    assert first_token not in {first_record.token_hash, second_record.token_hash}


def test_token_authentication_returns_identity_from_database(
    api_client: TestClient, db_session: Session
) -> None:
    token = api_client.post("/api/eval/token", json=request_payload()).json()["token"]

    principal = BearerTokenAuthenticator().authenticate(db_session, token)

    assert isinstance(principal, AuthenticatedPrincipal)
    assert isinstance(principal.user_id, UUID)
    assert principal.account_type == "evaluation"


@pytest.mark.parametrize("header", [None, "Bearer invalid-token"])
def test_protected_dependency_rejects_missing_or_invalid_tokens(
    api_client: TestClient, header: str | None
) -> None:
    # A protected test route is attached only to this test application instance.
    from fastapi import Depends, FastAPI

    from twiggy_genie.api.dependencies import get_authenticated_principal

    protected_app = FastAPI()
    protected_app.dependency_overrides.update(app.dependency_overrides)

    @protected_app.get("/protected")
    def protected(
        principal: AuthenticatedPrincipal = Depends(get_authenticated_principal),  # noqa: B008
    ) -> dict[str, str]:
        return {"user_id": str(principal.user_id)}

    with TestClient(protected_app) as client:
        headers = {"Authorization": header} if header else None
        response = client.get("/protected", headers=headers)
    assert response.status_code == 401


def test_expired_and_revoked_tokens_are_rejected(db_session: Session) -> None:
    from datetime import UTC, datetime, timedelta

    user = User(account_type="evaluation", username="eval_expiry_test", password_hash=None)
    db_session.add(user)
    db_session.flush()
    now = datetime.now(UTC)
    expired = AuthToken(
        user_id=user.id,
        token_hash=sha256(b"expired-test-token").hexdigest(),
        created_at=now - timedelta(hours=2),
        expires_at=now - timedelta(hours=1),
    )
    revoked = AuthToken(
        user_id=user.id,
        token_hash=sha256(b"revoked-test-token").hexdigest(),
        created_at=now - timedelta(hours=2),
        expires_at=now + timedelta(hours=1),
        revoked_at=now,
    )
    db_session.add_all([expired, revoked])
    db_session.commit()

    authenticator = BearerTokenAuthenticator()
    assert authenticator.authenticate(db_session, "expired-test-token") is None
    assert authenticator.authenticate(db_session, "revoked-test-token") is None


def test_expired_and_revoked_tokens_return_http_401(
    api_client: TestClient, db_session: Session
) -> None:
    from datetime import UTC, datetime, timedelta

    from fastapi import Depends, FastAPI

    from twiggy_genie.api.dependencies import get_authenticated_principal

    user = User(account_type="evaluation", username=f"eval_http_{uuid4().hex}")
    db_session.add(user)
    db_session.flush()
    now = datetime.now(UTC)
    expired_token = "http-expired-" + uuid4().hex
    revoked_token = "http-revoked-" + uuid4().hex
    db_session.add_all(
        [
            AuthToken(
                user_id=user.id,
                token_hash=sha256(expired_token.encode()).hexdigest(),
                created_at=now - timedelta(hours=2),
                expires_at=now - timedelta(hours=1),
            ),
            AuthToken(
                user_id=user.id,
                token_hash=sha256(revoked_token.encode()).hexdigest(),
                created_at=now - timedelta(hours=2),
                expires_at=now + timedelta(hours=1),
                revoked_at=now,
            ),
        ]
    )
    db_session.commit()

    protected_app = FastAPI()
    protected_app.dependency_overrides.update(app.dependency_overrides)

    @protected_app.get("/protected")
    def protected(
        principal: AuthenticatedPrincipal = Depends(get_authenticated_principal),  # noqa: B008
    ) -> dict[str, str]:
        return {"user_id": str(principal.user_id)}

    with TestClient(protected_app) as client:
        expired_response = client.get(
            "/protected", headers={"Authorization": f"Bearer {expired_token}"}
        )
        revoked_response = client.get(
            "/protected", headers={"Authorization": f"Bearer {revoked_token}"}
        )

    assert expired_response.status_code == 401
    assert revoked_response.status_code == 401


@pytest.mark.parametrize(
    "payload",
    [
        {"profile": {"diet": "gluten-free", "allergens": [], "city": "Chennai"}},
        {"profile": {"diet": "veg", "allergens": [], "budget": 100}},
        {"profile": {"diet": "veg", "allergens": [], "city": "Chennai", "extra": 1}},
        {"profile": {"diet": "veg", "allergens": [], "city": "Chennai", "budget": True}},
    ],
)
def test_endpoint_returns_422_for_invalid_body_without_creating_users(
    api_client: TestClient, db_session: Session, payload: dict[str, object]
) -> None:
    before = db_session.scalar(select(func.count()).select_from(User))

    response = api_client.post("/api/eval/token", json=payload)

    after = db_session.scalar(select(func.count()).select_from(User))
    assert response.status_code == 422
    assert before == after


def test_failed_token_insert_rolls_back_fresh_user(
    postgres_session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    import twiggy_genie.application.auth as auth_module

    fixed_token = f"fixed-test-token-{uuid4().hex}"
    profile = EvaluationProfileInput.model_validate(
        {"diet": "veg", "allergens": [], "city": "Chennai"}
    )

    existing_user_id = uuid4()
    now = datetime.now(UTC)
    with postgres_session_factory() as count_session:
        existing_user = User(
            id=existing_user_id,
            account_type="evaluation",
            username=f"eval_existing_{uuid4().hex}",
            password_hash=None,
        )
        existing_token = AuthToken(
            user_id=existing_user_id,
            token_hash=sha256(fixed_token.encode()).hexdigest(),
            created_at=now,
            expires_at=now + timedelta(hours=12),
        )
        existing_user.auth_tokens.append(existing_token)
        count_session.add(existing_user)
        count_session.commit()

        before = count_session.scalar(select(func.count()).select_from(User))
        profiles_before = count_session.scalar(select(func.count()).select_from(UserProfile))

    monkeypatch.setattr(auth_module, "generate_bearer_token", lambda: fixed_token)
    with postgres_session_factory() as session:
        service = EvaluationTokenService(session)
        with pytest.raises(IntegrityError):
            service.create_token(profile)

    with postgres_session_factory() as count_session:
        after = count_session.scalar(select(func.count()).select_from(User))
        profiles_after = count_session.scalar(select(func.count()).select_from(UserProfile))

    assert before == after
    assert profiles_before == profiles_after


def test_postgresql_enforces_account_and_json_array_constraints(db_session: Session) -> None:
    invalid_account = User(
        account_type="evaluation",
        username=f"eval_invalid_{uuid4().hex}",
        password_hash="must-not-be-set",
    )
    db_session.add(invalid_account)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()

    user = User(account_type="evaluation", username=f"eval_json_{uuid4().hex}")
    db_session.add(user)
    db_session.flush()
    db_session.add(
        UserProfile(
            user_id=user.id,
            city="Chennai",
            diet="veg",
            allergens={"not": "an array"},  # type: ignore[arg-type]
        )
    )
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_authenticator_rejects_unknown_token_without_returning_user_identity(
    db_session: Session,
) -> None:
    assert BearerTokenAuthenticator().authenticate(db_session, "unknown-test-token") is None
