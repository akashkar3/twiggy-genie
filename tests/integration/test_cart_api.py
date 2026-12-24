"""PostgreSQL-backed tests for authenticated persistent cart operations."""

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
    """Use a unique schema in an explicitly named PostgreSQL test database."""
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

    schema_name = f"twiggy_cart_api_test_{uuid4().hex}"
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
def cart_api(
    tmp_path: Path, postgres_session_factory: sessionmaker[Session]
) -> Iterator[tuple[TestClient, sessionmaker[Session]]]:
    restaurants = [
        {
            "id": "R001",
            "name": "Open Chennai Kitchen",
            "city": "Chennai",
            "cuisine": "South Indian",
            "description": "test",
            "lat": 13.0,
            "lng": 80.0,
            "rating": 4.5,
            "open_hours": "10:00-22:00",
            "is_open": True,
            "price_band": 2,
        },
        {
            "id": "R002",
            "name": "Second Chennai Kitchen",
            "city": "Chennai",
            "cuisine": "North Indian",
            "description": "test",
            "lat": 13.1,
            "lng": 80.1,
            "rating": 4.0,
            "open_hours": "10:00-22:00",
            "is_open": True,
            "price_band": 1,
        },
        {
            "id": "R003",
            "name": "Closed Chennai Kitchen",
            "city": "Chennai",
            "cuisine": "South Indian",
            "description": "test",
            "lat": 13.2,
            "lng": 80.2,
            "rating": 4.1,
            "open_hours": "10:00-22:00",
            "is_open": False,
            "price_band": 1,
        },
    ]
    dishes = [
        {
            "id": "D001",
            "restaurant_id": "R001",
            "name": "Jain Masala Dosa",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 2,
            "allergens": [],
            "price": 250,
            "prep_minutes": 15,
            "rating": 4.2,
        },
        {
            "id": "D002",
            "restaurant_id": "R001",
            "name": "Egg Fried Rice",
            "veg_type": "egg",
            "jain_friendly": True,
            "spice_level": 2,
            "allergens": [],
            "price": 180,
            "prep_minutes": 12,
            "rating": 4.0,
        },
        {
            "id": "D003",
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
            "id": "D004",
            "restaurant_id": "R002",
            "name": "North Indian Thali",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 2,
            "allergens": [],
            "price": 320,
            "prep_minutes": 20,
            "rating": 4.1,
        },
        {
            "id": "D005",
            "restaurant_id": "R003",
            "name": "Closed Kitchen Dosa",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 1,
            "allergens": [],
            "price": 120,
            "prep_minutes": 10,
            "rating": 4.0,
        },
        {
            "id": "D006",
            "restaurant_id": "R001",
            "name": "Chicken Biryani",
            "veg_type": "nonveg",
            "jain_friendly": True,
            "spice_level": 3,
            "allergens": [],
            "price": 280,
            "prep_minutes": 25,
            "rating": 4.3,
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


def _token_for_profile(
    factory: sessionmaker[Session], *, diet: str = "jain", allergens: list[str] | None = None
) -> str:
    with factory() as session:
        profile = EvaluationProfileInput.model_validate(
            {
                "diet": diet,
                "allergens": allergens or [],
                "city": "Chennai",
                "budget": 500,
            }
        )
        return EvaluationTokenService(session).create_token(profile)


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_cart_create_get_and_repeated_create_return_one_active_cart(
    cart_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = cart_api
    token = _token_for_profile(factory)

    created = client.post("/api/cart", headers=_headers(token))
    repeated = client.post("/api/cart", headers=_headers(token))
    retrieved = client.get("/api/cart", headers=_headers(token))

    assert created.status_code == 200
    assert repeated.status_code == 200
    assert retrieved.status_code == 200
    assert created.json()["cart_id"] == repeated.json()["cart_id"]
    assert created.json()["cart_id"] == retrieved.json()["cart_id"]
    assert created.json()["status"] == "active"
    assert created.json()["items"] == []
    with factory() as session:
        user_id = session.scalar(
            select(AuthToken.user_id).where(AuthToken.token_hash == hash_bearer_token(token))
        )
        active_carts = session.scalars(
            select(Cart).where(Cart.user_id == user_id, Cart.status == "active")
        ).all()
    assert len(active_carts) == 1


def test_cart_add_update_remove_and_clear_use_dataset_prices(
    cart_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = cart_api
    token = _token_for_profile(factory)
    headers = _headers(token)
    cart_id = client.post("/api/cart", headers=headers).json()["cart_id"]

    added = client.post(
        "/api/cart/items", json={"dish_id": " D001 ", "quantity": 2}, headers=headers
    )
    assert added.status_code == 200
    assert added.json()["cart_id"] == cart_id
    assert added.json()["restaurant_id"] == "R001"
    assert added.json()["items"] == [
        {
            "dish_id": "D001",
            "dish_name": "Jain Masala Dosa",
            "quantity": 2,
            "unit_price_rupees": 250,
            "line_total_rupees": 500,
        }
    ]
    assert added.json()["subtotal_rupees"] == 500
    assert "user_id" not in added.json()

    added_again = client.post(
        "/api/cart/items", json={"dish_id": "D001", "quantity": 1}, headers=headers
    )
    assert added_again.status_code == 200
    assert added_again.json()["items"][0]["quantity"] == 3
    assert added_again.json()["subtotal_rupees"] == 750

    updated = client.patch("/api/cart/items/D001", json={"quantity": 4}, headers=headers)
    assert updated.status_code == 200
    assert updated.json()["subtotal_rupees"] == 1000

    removed = client.delete("/api/cart/items/D001", headers=headers)
    assert removed.status_code == 200
    assert removed.json()["items"] == []
    assert removed.json()["restaurant_id"] is None

    client.post("/api/cart/items", json={"dish_id": "D001"}, headers=headers)
    cleared = client.delete("/api/cart", headers=headers)
    assert cleared.status_code == 200
    assert cleared.json()["items"] == []
    assert cleared.json()["subtotal_rupees"] == 0
    assert cleared.json()["restaurant_id"] is None


def test_cart_enforces_profile_diet_and_allergens(
    cart_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = cart_api
    token = _token_for_profile(factory, diet="jain", allergens=["peanut"])
    headers = _headers(token)

    allowed = client.post("/api/cart/items", json={"dish_id": "D001"}, headers=headers)
    egg = client.post("/api/cart/items", json={"dish_id": "D002"}, headers=headers)
    nonveg = client.post("/api/cart/items", json={"dish_id": "D006"}, headers=headers)
    allergen = client.post("/api/cart/items", json={"dish_id": "D003"}, headers=headers)

    assert allowed.status_code == 200
    assert egg.status_code == 422
    assert nonveg.status_code == 422
    assert allergen.status_code == 422
    assert [item["dish_id"] for item in allowed.json()["items"]] == ["D001"]


@pytest.mark.parametrize(
    ("diet", "dish_id", "expected_status"),
    [
        ("veg", "D002", 422),
        ("eggetarian", "D002", 200),
        ("eggetarian", "D006", 422),
        ("nonveg", "D006", 200),
    ],
)
def test_cart_uses_each_profile_diet_mapping(
    cart_api: tuple[TestClient, sessionmaker[Session]],
    diet: str,
    dish_id: str,
    expected_status: int,
) -> None:
    client, factory = cart_api
    token = _token_for_profile(factory, diet=diet)

    response = client.post("/api/cart/items", json={"dish_id": dish_id}, headers=_headers(token))

    assert response.status_code == expected_status


@pytest.mark.parametrize("quantity", [0, -1, True, 1.5, "2"])
def test_cart_rejects_invalid_quantities(
    cart_api: tuple[TestClient, sessionmaker[Session]], quantity: object
) -> None:
    client, factory = cart_api
    token = _token_for_profile(factory)

    response = client.post(
        "/api/cart/items", json={"dish_id": "D001", "quantity": quantity}, headers=_headers(token)
    )

    assert response.status_code == 422


def test_cart_rejects_unknown_dish_closed_restaurant_and_mixed_restaurants(
    cart_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = cart_api
    token = _token_for_profile(factory, diet="nonveg")
    headers = _headers(token)

    unknown = client.post("/api/cart/items", json={"dish_id": "D999"}, headers=headers)
    closed = client.post("/api/cart/items", json={"dish_id": "D005"}, headers=headers)
    first = client.post("/api/cart/items", json={"dish_id": "D001"}, headers=headers)
    mismatch = client.post("/api/cart/items", json={"dish_id": "D004"}, headers=headers)
    cart_after_rejection = client.get("/api/cart", headers=headers)

    assert unknown.status_code == 404
    assert closed.status_code == 409
    assert first.status_code == 200
    assert mismatch.status_code == 409
    assert cart_after_rejection.status_code == 200
    assert cart_after_rejection.json()["cart_id"] == first.json()["cart_id"]
    assert [item["dish_id"] for item in cart_after_rejection.json()["items"]] == ["D001"]


def test_cart_rejects_update_or_remove_of_missing_items(
    cart_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = cart_api
    token = _token_for_profile(factory)
    headers = _headers(token)
    client.post("/api/cart", headers=headers)

    updated = client.patch("/api/cart/items/D001", json={"quantity": 2}, headers=headers)
    removed = client.delete("/api/cart/items/D001", headers=headers)

    assert updated.status_code == 404
    assert removed.status_code == 404


def test_cart_items_are_isolated_by_authenticated_user(
    cart_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = cart_api
    first_headers = _headers(_token_for_profile(factory))
    second_headers = _headers(_token_for_profile(factory))

    first = client.post("/api/cart/items", json={"dish_id": "D001"}, headers=first_headers)
    second_before_create = client.get("/api/cart", headers=second_headers)
    second = client.post("/api/cart", headers=second_headers)

    assert first.status_code == 200
    assert second_before_create.status_code == 404
    assert second.status_code == 200
    assert second.json()["cart_id"] != first.json()["cart_id"]
    assert second.json()["items"] == []


def test_cart_rejects_client_price_and_user_identity_fields(
    cart_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = cart_api
    token = _token_for_profile(factory)

    response = client.post(
        "/api/cart/items",
        json={"dish_id": "D001", "quantity": 1, "price": 1, "user_id": str(uuid4())},
        headers=_headers(token),
    )

    assert response.status_code == 422
