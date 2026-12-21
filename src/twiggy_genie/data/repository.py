"""Read and validate the local Twiggy Genie JSON datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from twiggy_genie.domain.models import Dish, Restaurant

ModelT = TypeVar("ModelT", bound=BaseModel)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "twiggy_genie_v1"


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be read or does not match its schema."""


class DatasetRepository:
    """Load validated restaurant and dish records from a dataset directory.

    Args:
        data_dir: Directory containing ``restaurants.json`` and ``dishes.json``.
            Defaults to the repository's existing ``twiggy_genie_v1`` folder.
    """

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

    def load_restaurants(self) -> list[Restaurant]:
        """Load, validate, and return all restaurant records in file order."""
        return self._load_records("restaurants.json", Restaurant)

    def load_dishes(self) -> list[Dish]:
        """Load, validate, and return all dish records in file order."""
        return self._load_records("dishes.json", Dish)

    def load_catalog(self) -> tuple[list[Restaurant], list[Dish]]:
        """Load both datasets and verify every dish refers to a known restaurant."""
        restaurants = self.load_restaurants()
        dishes = self.load_dishes()
        restaurant_ids = {restaurant.id for restaurant in restaurants}
        unknown_restaurants = sorted(
            {dish.restaurant_id for dish in dishes if dish.restaurant_id not in restaurant_ids}
        )
        if unknown_restaurants:
            raise DatasetLoadError(
                "dishes.json contains restaurant_id values with no matching restaurant: "
                + ", ".join(unknown_restaurants)
            )
        return restaurants, dishes

    def _load_records(self, filename: str, model: type[ModelT]) -> list[ModelT]:
        """Read a JSON array and validate each record with its Pydantic model."""
        path = self.data_dir / filename
        try:
            with path.open("r", encoding="utf-8") as dataset_file:
                payload: Any = json.load(dataset_file)
        except FileNotFoundError as exc:
            raise DatasetLoadError(f"Dataset file not found: {path}") from exc
        except json.JSONDecodeError as exc:
            raise DatasetLoadError(
                f"Malformed JSON in {path} at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            ) from exc
        except OSError as exc:
            raise DatasetLoadError(f"Could not read dataset file {path}: {exc}") from exc

        if not isinstance(payload, list):
            raise DatasetLoadError(f"Expected a JSON array in {path}")

        records: list[ModelT] = []
        for index, raw_record in enumerate(payload):
            try:
                records.append(model.model_validate(raw_record))
            except (ValidationError, ValueError, TypeError) as exc:
                raise DatasetLoadError(f"Invalid record at {path}, index {index}: {exc}") from exc

        ids = [record.id for record in records]
        if len(ids) != len(set(ids)):
            raise DatasetLoadError(f"Duplicate record id found in {path}")
        return records
