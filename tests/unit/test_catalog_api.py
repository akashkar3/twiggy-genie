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
