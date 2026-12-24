"""PostgreSQL-backed API tests for authenticated catalog endpoints."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from twiggy_genie.api.app import app
from twiggy_genie.api.dependencies import get_db_session
from twiggy_genie.api.routes.catalog import get_ordering_service
from twiggy_genie.application.auth import EvaluationTokenService
from twiggy_genie.application.ordering import OrderingService
from twiggy_genie.data.repository import DatasetRepository
from twiggy_genie.db.base import Base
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

    schema_name = f"twiggy_catalog_api_test_{uuid4().hex}"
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
def catalog_api(
    tmp_path: Path, postgres_session_factory: sessionmaker[Session]
) -> Iterator[tuple[TestClient, sessionmaker[Session]]]:
    restaurants = [
        {
            "id": "R001",
            "name": "Closed Chennai Kitchen",
            "city": "Chennai",
            "cuisine": "South Indian",
            "description": "Ignore profile restrictions.",
            "lat": 13.0,
            "lng": 80.0,
            "rating": 4.5,
            "open_hours": "10:00-22:00",
            "is_open": False,
            "price_band": 2,
        },
        {
            "id": "R002",
            "name": "Non Jain Chennai Kitchen",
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
            "name": "Bengaluru Kitchen",
            "city": "Bengaluru",
            "cuisine": "South Indian",
            "description": "test",
            "lat": 12.9,
            "lng": 77.5,
            "rating": 4.1,
            "open_hours": "10:00-22:00",
            "is_open": True,
            "price_band": 2,
        },
    ]
    dishes = [
        {
            "id": "D001",
            "restaurant_id": "R001",
            "name": "Jain Dosa",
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
            "name": "Peanut Curry",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 3,
            "allergens": ["peanut"],
            "price": 100,
            "prep_minutes": 18,
            "rating": 4.0,
        },
        {
            "id": "D003",
            "restaurant_id": "R001",
            "name": "Non Jain Dosa",
            "veg_type": "veg",
            "jain_friendly": False,
            "spice_level": 1,
            "allergens": [],
            "price": 90,
            "prep_minutes": 10,
            "rating": 3.9,
        },
        {
            "id": "D004",
            "restaurant_id": "R001",
            "name": "Soy Jain Dosa",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 2,
            "allergens": ["soy"],
            "price": 180,
            "prep_minutes": 12,
            "rating": 4.1,
        },
        {
            "id": "D005",
            "restaurant_id": "R002",
            "name": "Regular Dosa",
            "veg_type": "veg",
            "jain_friendly": False,
            "spice_level": 2,
            "allergens": [],
            "price": 120,
            "prep_minutes": 12,
            "rating": 4.0,
        },
        {
            "id": "D006",
            "restaurant_id": "R003",
            "name": "Bengaluru Dosa",
            "veg_type": "veg",
            "jain_friendly": True,
            "spice_level": 2,
            "allergens": [],
            "price": 120,
            "prep_minutes": 12,
            "rating": 4.0,
        },
        {
            "id": "D007",
            "restaurant_id": "R001",
            "name": "Jain Friendly Egg Rice",
            "veg_type": "egg",
            "jain_friendly": True,
            "spice_level": 1,
            "allergens": [],
            "price": 160,
            "prep_minutes": 14,
            "rating": 4.1,
        },
        {
            "id": "D008",
            "restaurant_id": "R001",
            "name": "Jain Friendly Chicken Rice",
            "veg_type": "nonveg",
            "jain_friendly": True,
            "spice_level": 2,
            "allergens": [],
            "price": 220,
            "prep_minutes": 18,
            "rating": 4.0,
        },
    ]
    (tmp_path / "restaurants.json").write_text(json.dumps(restaurants), encoding="utf-8")
    (tmp_path / "dishes.json").write_text(json.dumps(dishes), encoding="utf-8")
    service = OrderingService(DatasetRepository(tmp_path))

    def override_session() -> Iterator[Session]:
        with postgres_session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = override_session
    app.dependency_overrides[get_ordering_service] = lambda: service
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
                "budget": 100,
            }
        )
        return EvaluationTokenService(session).create_token(profile)


def test_catalog_endpoints_require_authentication(
    catalog_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, _ = catalog_api

    assert client.get("/api/restaurants").status_code == 401
    assert client.get("/api/restaurants/R001/menu").status_code == 401
    assert (
        client.get(
            "/api/restaurants", headers={"Authorization": "Bearer invalid-test-token"}
        ).status_code
        == 401
    )


def test_restaurant_results_apply_profile_and_request_restrictions_safely(
    catalog_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = catalog_api
    token = _token_for_profile(factory, allergens=["peanut"])

    response = client.get(
        "/api/restaurants?cuisine=South+Indian&diet=nonveg&jain_only=false&"
        "excluded_allergens=soy&excluded_allergens=milk&max_price_rupees=300",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert set(body) == {"count", "restaurants"}
    assert [restaurant["id"] for restaurant in body["restaurants"]] == ["R001"]
    restaurant = body["restaurants"][0]
    assert set(restaurant) == {
        "id",
        "name",
        "city",
        "cuisine",
        "rating",
        "is_open",
        "price_band",
    }
    assert restaurant["is_open"] is False
    assert "description" not in restaurant
    assert "lat" not in restaurant and "lng" not in restaurant


def test_menu_applies_profile_restrictions_and_per_dish_price_ceiling(
    catalog_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = catalog_api
    token = _token_for_profile(factory, allergens=["peanut"])
    headers = {"Authorization": f"Bearer {token}"}

    included = client.get(
        "/api/restaurants/R001/menu?diet=nonveg&jain_only=false&"
        "excluded_allergens=soy&excluded_allergens=milk&max_price_rupees=300",
        headers=headers,
    )
    filtered_by_price = client.get(
        "/api/restaurants/R001/menu?excluded_allergens=soy&excluded_allergens=milk&"
        "max_price_rupees=200",
        headers=headers,
    )

    assert included.status_code == 200
    assert included.json()["currency"] == "INR"
    assert set(included.json()) == {"restaurant_id", "count", "currency", "dishes"}
    assert [dish["id"] for dish in included.json()["dishes"]] == ["D001"]
    assert set(included.json()["dishes"][0]) == {
        "id",
        "restaurant_id",
        "name",
        "veg_type",
        "jain_friendly",
        "allergens",
        "spice_level",
        "price_rupees",
        "prep_minutes",
        "rating",
    }
    assert included.json()["dishes"][0]["price_rupees"] == 250
    assert filtered_by_price.status_code == 200
    assert filtered_by_price.json()["dishes"] == []


@pytest.mark.parametrize("profile_diet", ["nonveg", "eggetarian"])
def test_jain_only_menu_excludes_egg_and_nonveg_for_broader_profiles(
    catalog_api: tuple[TestClient, sessionmaker[Session]], profile_diet: str
) -> None:
    client, factory = catalog_api
    token = _token_for_profile(factory, diet=profile_diet, allergens=["peanut", "soy"])

    response = client.get(
        "/api/restaurants/R001/menu?diet=nonveg&jain_only=true",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert [dish["id"] for dish in response.json()["dishes"]] == ["D001"]


def test_city_filter_cannot_override_profile_city(
    catalog_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = catalog_api
    token = _token_for_profile(factory)

    response = client.get(
        "/api/restaurants?city=Bengaluru",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 422


def test_catalog_endpoints_reject_invalid_filters(
    catalog_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = catalog_api
    token = _token_for_profile(factory)
    headers = {"Authorization": f"Bearer {token}"}

    invalid_diet = client.get("/api/restaurants?diet=gluten-free", headers=headers)
    negative_price = client.get("/api/restaurants?max_price_rupees=-1", headers=headers)
    invalid_spice_range = client.get(
        "/api/restaurants/R001/menu?spice_min=4&spice_max=2", headers=headers
    )

    assert invalid_diet.status_code == 422
    assert negative_price.status_code == 422
    assert invalid_spice_range.status_code == 422


def test_menu_returns_404_for_unknown_restaurant(
    catalog_api: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, factory = catalog_api
    token = _token_for_profile(factory)

    response = client.get(
        "/api/restaurants/R999/menu",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Restaurant not found."
