"""PostgreSQL integration tests for the authenticated persistent order API."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from twiggy_genie.api.app import app
from twiggy_genie.api.dependencies import get_db_session
from twiggy_genie.api.routes.catalog import get_ordering_service
from twiggy_genie.application.auth import EvaluationTokenService, hash_bearer_token
from twiggy_genie.application.ordering import OrderingService
from twiggy_genie.data.repository import DatasetRepository
from twiggy_genie.db.base import Base
from twiggy_genie.db.commerce_models import Cart
from twiggy_genie.db.models import AuthToken
from twiggy_genie.schemas.evaluation import EvaluationProfileInput


@pytest.fixture(scope="module")
def postgres_session_factory() -> Iterator[sessionmaker[Session]]:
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
    schema_name = f"twiggy_order_api_test_{uuid4().hex}"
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
        yield sessionmaker(bind=engine, expire_on_commit=False)
    finally:
        if engine is not None:
            engine.dispose()
        with admin_engine.begin() as connection:
            connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE')
        admin_engine.dispose()


@pytest.fixture
def order_api(
    tmp_path: Path, postgres_session_factory: sessionmaker[Session]
) -> Iterator[tuple[TestClient, sessionmaker[Session]]]:
    restaurants = [
        {
            "id": "R001",
            "name": "Open",
            "city": "Chennai",
            "cuisine": "South",
            "description": "test",
            "lat": 13.0,
            "lng": 80.0,
            "rating": 4.5,
            "open_hours": "10-22",
            "is_open": True,
            "price_band": 2,
        },
        {
            "id": "R002",
            "name": "Closed",
            "city": "Chennai",
            "cuisine": "South",
            "description": "test",
            "lat": 13.1,
            "lng": 80.1,
            "rating": 4.0,
            "open_hours": "10-22",
            "is_open": False,
            "price_band": 1,
        },
    ]
    dishes = [
        {
            "id": "D001",
            "restaurant_id": "R001",
            "name": "Jain Dosa",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 1,
            "allergens": [],
            "price": 250,
            "prep_minutes": 15,
            "rating": 4.2,
        },
        {
            "id": "D002",
            "restaurant_id": "R001",
            "name": "Peanut Dosa",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 1,
            "allergens": ["peanut"],
            "price": 140,
            "prep_minutes": 10,
            "rating": 4.0,
        },
        {
            "id": "D003",
            "restaurant_id": "R002",
            "name": "Closed Dosa",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 1,
            "allergens": [],
            "price": 120,
            "prep_minutes": 10,
            "rating": 4.0,
        },
    ]
    (tmp_path / "restaurants.json").write_text(json.dumps(restaurants), encoding="utf-8")
    (tmp_path / "dishes.json").write_text(json.dumps(dishes), encoding="utf-8")
    ordering_service = OrderingService(DatasetRepository(tmp_path))

    def override_session() -> Iterator[Session]:
        with postgres_session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = override_session
    app.dependency_overrides[get_ordering_service] = lambda: ordering_service
    try:
        with TestClient(app) as client:
            yield client, postgres_session_factory
    finally:
        app.dependency_overrides.pop(get_db_session, None)
        app.dependency_overrides.pop(get_ordering_service, None)


def _token(
    factory: sessionmaker[Session],
    *,
    diet: str = "jain",
    allergens: list[str] | None = None,
    address: str = "10 Test Road",
) -> str:
    profile = EvaluationProfileInput.model_validate(
        {
            "diet": diet,
            "allergens": allergens or [],
            "city": "Chennai",
            "budget": 500,
            "address": address,
        }
    )
    with factory() as session:
        return EvaluationTokenService(session).create_token(profile)


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _user_id(factory: sessionmaker[Session], token: str):
    with factory() as session:
        return session.scalar(
            select(AuthToken.user_id).where(AuthToken.token_hash == hash_bearer_token(token))
        )


def test_create_order_snapshots_prices_and_checks_out_cart(order_api) -> None:
    client, factory = order_api
    token = _token(factory)
    assert (
        client.post(
            "/api/cart/items", headers=_headers(token), json={"dish_id": "D001", "quantity": 2}
        ).status_code
        == 200
    )
    created = client.post("/api/orders", headers=_headers(token), json={})
    assert created.status_code == 201
    body = created.json()
    assert body["restaurant_id"] == "R001"
    assert body["status"] == "PLACED"
    assert body["total_rupees"] == 500
    assert body["delivery_address"] == "10 Test Road"
    assert body["items"][0]["dish_name"] == "Jain Dosa"
    assert body["items"][0]["unit_price_rupees"] == 250
    with factory() as session:
        cart = session.scalar(select(Cart).where(Cart.status == "checked_out"))
        assert cart is not None
        assert cart.status == "checked_out"


def test_empty_cart_closed_restaurant_and_duplicate_are_rejected(order_api) -> None:
    client, factory = order_api
    token = _token(factory)
    assert client.post("/api/orders", headers=_headers(token)).status_code == 409

    client.post("/api/cart/items", headers=_headers(token), json={"dish_id": "D001", "quantity": 1})
    first = client.post("/api/orders", headers=_headers(token), json={})
    assert first.status_code == 201
    assert client.post("/api/orders", headers=_headers(token), json={}).status_code == 409


def test_diet_allergen_closed_and_unknown_cart_rules(order_api) -> None:
    client, factory = order_api
    peanut_token = _token(factory, allergens=["peanut"])
    assert (
        client.post(
            "/api/cart/items", headers=_headers(peanut_token), json={"dish_id": "D002"}
        ).status_code
        == 422
    )

    closed_token = _token(factory)
    assert (
        client.post(
            "/api/cart/items", headers=_headers(closed_token), json={"dish_id": "D003"}
        ).status_code
        == 409
    )


def test_order_history_detail_track_cancel_and_ownership(order_api) -> None:
    client, factory = order_api
    owner_token = _token(factory)
    other_token = _token(factory)
    client.post(
        "/api/cart/items", headers=_headers(owner_token), json={"dish_id": "D001", "quantity": 1}
    )
    created = client.post("/api/orders", headers=_headers(owner_token), json={})
    order_id = created.json()["order_id"]

    assert client.get("/api/orders", headers=_headers(owner_token)).status_code == 200
    assert client.get(f"/api/orders/{order_id}", headers=_headers(owner_token)).status_code == 200
    assert (
        client.get(f"/api/orders/{order_id}/track", headers=_headers(owner_token)).json()["status"]
        == "PLACED"
    )
    assert client.get(f"/api/orders/{order_id}", headers=_headers(other_token)).status_code == 404
    assert (
        client.get(f"/api/orders/{order_id}/track", headers=_headers(other_token)).status_code
        == 404
    )
    assert (
        client.post(f"/api/orders/{order_id}/cancel", headers=_headers(owner_token)).status_code
        == 200
    )
    assert (
        client.post(f"/api/orders/{order_id}/cancel", headers=_headers(owner_token)).status_code
        == 409
    )


def test_strict_order_create_rejects_trusted_fields(order_api) -> None:
    client, factory = order_api
    token = _token(factory)
    for payload in (
        {"user_id": str(uuid4())},
        {"total_rupees": 1},
        {"status": "DELIVERED"},
        {"restaurant_id": "R001"},
        {"unit_price_rupees": 1},
    ):
        response = client.post("/api/orders", headers=_headers(token), json=payload)
        assert response.status_code == 422


def test_authentication_is_required(order_api) -> None:
    client, _ = order_api
    assert client.post("/api/orders").status_code == 401
    assert client.get("/api/orders").status_code == 401
