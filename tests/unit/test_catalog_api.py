"""Unit tests for profile-aware catalog filtering."""

import json
from pathlib import Path
from typing import Literal
from uuid import uuid4

import pytest

from twiggy_genie.api.routes.catalog import resolve_catalog_filters
from twiggy_genie.application.ordering import OrderingService
from twiggy_genie.data.repository import DatasetRepository
from twiggy_genie.db.models import UserProfile
from twiggy_genie.domain.models import Dish
from twiggy_genie.domain.policies import DietaryPreference, filter_dishes
from twiggy_genie.schemas.catalog import CatalogDiet


def _profile(diet: str, allergens: list[str] | None = None) -> UserProfile:
    return UserProfile(
        user_id=uuid4(),
        city="Chennai",
        diet=diet,
        allergens=allergens or [],
        default_budget_rupees=500,
    )


@pytest.mark.parametrize(
    ("profile_diet", "requested_diet", "expected_diet", "expected_jain"),
    [
        ("veg", "nonveg", "veg", False),
        ("eggetarian", "nonveg", "egg", False),
        ("nonveg", "veg", "veg", False),
        ("jain", "nonveg", "veg", True),
        ("nonveg", "jain", "veg", True),
    ],
)
def test_request_diet_cannot_relax_profile(
    profile_diet: str,
    requested_diet: CatalogDiet,
    expected_diet: str,
    expected_jain: bool,
) -> None:
    filters = resolve_catalog_filters(_profile(profile_diet), requested_diet=requested_diet)

    assert filters.diet == expected_diet
    assert filters.jain_only is expected_jain


def test_profile_allergens_and_jain_restriction_are_preserved() -> None:
    filters = resolve_catalog_filters(
        _profile("jain", ["peanut"]),
        requested_diet="nonveg",
        requested_excluded_allergens=["soy"],
        requested_jain_only=False,
    )

    assert filters.diet == "veg"
    assert filters.jain_only is True
    assert filters.excluded_allergens == ("peanut", "soy")


def _dish(dish_id: str, veg_type: Literal["veg", "egg", "nonveg"], jain_friendly: bool) -> Dish:
    return Dish(
        id=dish_id,
        restaurant_id="R001",
        name=dish_id,
        veg_type=veg_type,
        jain_friendly=jain_friendly,
        spice_level=1,
        allergens=[],
        price=100,
        prep_minutes=10,
        rating=4.0,
    )


@pytest.mark.parametrize("diet", ["egg", "nonveg"])
def test_jain_only_policy_excludes_egg_and_nonveg_dishes(diet: DietaryPreference) -> None:
    dishes = [
        _dish("D-VEG-JAIN", "veg", True),
        _dish("D-EGG-JAIN", "egg", True),
        _dish("D-NONVEG-JAIN", "nonveg", True),
        _dish("D-VEG-NONJAIN", "veg", False),
    ]

    eligible = filter_dishes(dishes, diet=diet, jain_only=True)

    assert [dish.id for dish in eligible] == ["D-VEG-JAIN"]


@pytest.mark.parametrize(
    ("profile_diet", "expected_diet"),
    [("nonveg", "nonveg"), ("eggetarian", "egg")],
)
def test_jain_only_request_remains_vegetarian_for_broader_profiles(
    profile_diet: str, expected_diet: str
) -> None:
    filters = resolve_catalog_filters(_profile(profile_diet), requested_jain_only=True)
    dishes = [
        _dish("D-VEG-JAIN", "veg", True),
        _dish("D-EGG-JAIN", "egg", True),
        _dish("D-NONVEG-JAIN", "nonveg", True),
    ]

    eligible = filter_dishes(
        dishes,
        diet=filters.diet,
        jain_only=filters.jain_only,
    )

    assert filters.diet == expected_diet
    assert [dish.id for dish in eligible] == ["D-VEG-JAIN"]


def _write_catalog(directory: Path) -> None:
    restaurants = [
        {
            "id": "R001",
            "name": "Closed Chennai Kitchen",
            "city": "Chennai",
            "cuisine": "South Indian",
            "description": "untrusted restaurant text",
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
    ]
    (directory / "restaurants.json").write_text(json.dumps(restaurants), encoding="utf-8")
    (directory / "dishes.json").write_text(json.dumps(dishes), encoding="utf-8")


def test_ordering_service_applies_diet_allergen_jain_and_price_filters(tmp_path: Path) -> None:
    _write_catalog(tmp_path)
    service = OrderingService(DatasetRepository(tmp_path))

    restaurants = service.find_restaurants(
        city="Chennai",
        diet="veg",
        excluded_allergens=["peanut", "soy"],
        jain_only=True,
        max_price_rupees=250,
    )
    menu = service.get_menu(
        "R001",
        diet="veg",
        excluded_allergens=["peanut", "soy"],
        jain_only=True,
        max_price_rupees=200,
    )

    assert [restaurant.id for restaurant in restaurants] == ["R001"]
    assert restaurants[0].is_open is False
    assert menu == []


def test_ordering_service_rejects_invalid_max_price_before_city_filter(tmp_path: Path) -> None:
    _write_catalog(tmp_path)
    service = OrderingService(DatasetRepository(tmp_path))

    with pytest.raises(ValueError, match="max_price_rupees"):
        service.find_restaurants(city="No matching city", max_price_rupees=-1)


def test_health_endpoint_returns_ok_without_auth() -> None:
    from fastapi.testclient import TestClient

    from twiggy_genie.api.app import app

    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_database_configuration_error_returns_safe_503() -> None:
    from fastapi.testclient import TestClient

    from twiggy_genie.api.app import app
    from twiggy_genie.db.config import DatabaseConfigurationError
    from twiggy_genie.db.session import get_db_session

    def broken_session() -> None:
        raise DatabaseConfigurationError("DATABASE_URL=postgresql+psycopg://secret")

    app.dependency_overrides[get_db_session] = broken_session
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/eval/token",
                json={"profile": {"diet": "veg", "allergens": [], "city": "Chennai"}},
            )
    finally:
        app.dependency_overrides.pop(get_db_session, None)

    assert response.status_code == 503
    assert response.json() == {"detail": "Database configuration is unavailable."}
    assert "secret" not in response.text


def test_get_engine_loads_dotenv_without_overriding_process_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import twiggy_genie.db.session as session_module

    calls: list[dict[str, object]] = []

    def fake_load_dotenv(**kwargs: object) -> bool:
        calls.append(dict(kwargs))
        return False

    monkeypatch.setattr(session_module, "load_dotenv", fake_load_dotenv)
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://test:test@localhost/twiggy_test")
    session_module.get_engine.cache_clear()
    try:
        engine = session_module.get_engine()
        engine.dispose()
    finally:
        session_module.get_engine.cache_clear()

    assert len(calls) == 1
    assert calls[0]["override"] is False


def test_get_dish_eta_endpoint_respects_auth_city_isolation_and_travel_minutes(
    tmp_path: Path,
) -> None:
    from fastapi.testclient import TestClient

    from twiggy_genie.api.app import app
    from twiggy_genie.api.dependencies import get_authenticated_principal
    from twiggy_genie.api.routes.catalog import get_ordering_service
    from twiggy_genie.application.auth import AuthenticatedPrincipal
    from twiggy_genie.db.session import get_db_session

    _write_catalog(tmp_path)
    user_id = uuid4()
    profile = _profile("veg")
    profile.user_id = user_id

    class FakeSession:
        def get(self, model: object, key: object) -> object:
            return profile if model is UserProfile and key == user_id else None

    with TestClient(app) as client:
        unauth = client.get("/api/dishes/D001/eta")
    assert unauth.status_code == 401

    app.dependency_overrides[get_authenticated_principal] = lambda: AuthenticatedPrincipal(
        user_id=user_id, account_type="evaluation"
    )
    app.dependency_overrides[get_db_session] = lambda: FakeSession()
    app.dependency_overrides[get_ordering_service] = lambda: OrderingService(
        DatasetRepository(tmp_path)
    )
    try:
        with TestClient(app) as client:
            no_travel = client.get("/api/dishes/D001/eta")
            with_travel = client.get("/api/dishes/D001/eta?travel_minutes=15")
            negative = client.get("/api/dishes/D001/eta?travel_minutes=-5")
            unknown = client.get("/api/dishes/D999/eta")
    finally:
        app.dependency_overrides.pop(get_authenticated_principal, None)
        app.dependency_overrides.pop(get_db_session, None)
        app.dependency_overrides.pop(get_ordering_service, None)

    assert no_travel.status_code == 200
    assert no_travel.json()["eta_minutes"] is None
    assert no_travel.json()["estimate_available"] is False
    assert with_travel.status_code == 200
    assert with_travel.json()["estimate_available"] is True
    assert with_travel.json()["eta_minutes"] == with_travel.json()["prep_minutes"] + 15
    assert negative.status_code == 422
    assert unknown.status_code == 404
