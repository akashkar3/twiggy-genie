"""Unit tests for dataset loading and validation."""

import json
from pathlib import Path

import pytest

from twiggy_genie.data.repository import DatasetLoadError, DatasetRepository
from twiggy_genie.domain.models import Dish, Restaurant


def write_dataset(directory: Path, filename: str, records: object) -> None:
    """Write a JSON test fixture into a temporary dataset directory."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(json.dumps(records), encoding="utf-8")


def restaurant_record(restaurant_id: str = "R001") -> dict[str, object]:
    return {
        "id": restaurant_id,
        "name": "Test Kitchen",
        "city": "Bengaluru",
        "cuisine": "South Indian",
        "description": "A test restaurant.",
        "lat": 13.04,
        "lng": 77.61,
        "rating": 4.5,
        "open_hours": "10:00-23:00",
        "is_open": True,
        "price_band": 2,
    }


def dish_record(dish_id: str = "D0001", restaurant_id: str = "R001") -> dict[str, object]:
    return {
        "id": dish_id,
        "restaurant_id": restaurant_id,
        "name": "Masala Dosa",
        "veg_type": "veg",
        "jain_friendly": False,
        "spice_level": 3,
        "allergens": [],
        "price": 250,
        "prep_minutes": 15,
        "rating": 4.2,
    }


def test_load_catalog_validates_records_and_preserves_ids(tmp_path: Path) -> None:
    write_dataset(tmp_path, "restaurants.json", [restaurant_record()])
    write_dataset(tmp_path, "dishes.json", [dish_record()])

    restaurants, dishes = DatasetRepository(tmp_path).load_catalog()

    assert isinstance(restaurants[0], Restaurant)
    assert isinstance(dishes[0], Dish)
    assert restaurants[0].id == "R001"
    assert dishes[0].id == "D0001"
    assert dishes[0].restaurant_id == restaurants[0].id


def test_load_catalog_rejects_unknown_restaurant_reference(tmp_path: Path) -> None:
    write_dataset(tmp_path, "restaurants.json", [restaurant_record()])
    write_dataset(tmp_path, "dishes.json", [dish_record(restaurant_id="R999")])

    with pytest.raises(DatasetLoadError, match="no matching restaurant"):
        DatasetRepository(tmp_path).load_catalog()


@pytest.mark.parametrize(
    ("filename", "load_method"),
    [("restaurants.json", "load_restaurants"), ("dishes.json", "load_dishes")],
)
def test_missing_dataset_file_has_clear_error(
    tmp_path: Path, filename: str, load_method: str
) -> None:
    with pytest.raises(DatasetLoadError, match=f"Dataset file not found:.*{filename}"):
        getattr(DatasetRepository(tmp_path), load_method)()


def test_malformed_json_has_clear_error(tmp_path: Path) -> None:
    (tmp_path / "restaurants.json").write_text("[{broken]", encoding="utf-8")

    with pytest.raises(DatasetLoadError, match="Malformed JSON in .*restaurants.json"):
        DatasetRepository(tmp_path).load_restaurants()


def test_invalid_record_identifies_file_and_index(tmp_path: Path) -> None:
    invalid_restaurant = restaurant_record()
    invalid_restaurant.pop("city")
    write_dataset(tmp_path, "restaurants.json", [invalid_restaurant])

    with pytest.raises(DatasetLoadError, match="restaurants.json, index 0"):
        DatasetRepository(tmp_path).load_restaurants()


def test_non_array_json_is_rejected(tmp_path: Path) -> None:
    write_dataset(tmp_path, "restaurants.json", {"id": "R001"})

    with pytest.raises(DatasetLoadError, match="Expected a JSON array"):
        DatasetRepository(tmp_path).load_restaurants()


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    write_dataset(tmp_path, "restaurants.json", [restaurant_record(), restaurant_record()])

    with pytest.raises(DatasetLoadError, match="Duplicate record id"):
        DatasetRepository(tmp_path).load_restaurants()
