"""Coordinate catalog workflows using the repository and domain policies."""

from __future__ import annotations

from collections.abc import Iterable

from twiggy_genie.data.repository import DatasetRepository
from twiggy_genie.domain.models import Dish, Restaurant
from twiggy_genie.domain.policies import (
    DietaryPreference,
    calculate_eta_minutes,
    calculate_total,
    ensure_restaurant_is_open,
    filter_dishes,
    filter_restaurants,
)


class CatalogItemNotFoundError(LookupError):
    """Raised when a requested restaurant or dish ID is absent from the catalog."""


class OrderingService:
    """Read-only ordering workflows over a validated dataset repository.

    The service prepares catalog results and calculations. It does not manage
    carts, place orders, or communicate with an MCP host or an LLM.
    """

    def __init__(self, repository: DatasetRepository | None = None) -> None:
        self.repository = repository or DatasetRepository()

    def find_restaurants(
        self,
        *,
        city: str | None = None,
        cuisine: str | None = None,
        diet: DietaryPreference | None = None,
        excluded_allergens: Iterable[str] = (),
        jain_only: bool = False,
        max_price_rupees: int | None = None,
    ) -> list[Restaurant]:
        """Find restaurants by location and optional menu eligibility filters.

        A restaurant must have at least one dish accepted by the requested
        menu filters whenever any are supplied. ``max_price_rupees`` limits
        individual dish prices, not a complete order. Discovery includes
        closed restaurants and retains dataset order.
        """
        if type(jain_only) is not bool:
            raise ValueError("jain_only must be a boolean")
        if isinstance(excluded_allergens, str):
            raise TypeError("excluded_allergens must be an iterable of allergen names")
        excluded_allergens = tuple(excluded_allergens)
        has_menu_filters = (
            diet is not None
            or bool(excluded_allergens)
            or jain_only
            or max_price_rupees is not None
        )
        if not has_menu_filters:
            return filter_restaurants(
                self.repository.load_restaurants(), city=city, cuisine=cuisine
            )

        restaurants, dishes = self.repository.load_catalog()
        eligible_dishes = filter_dishes(
            dishes,
            diet=diet,
            excluded_allergens=excluded_allergens,
            jain_only=jain_only,
            max_price_rupees=max_price_rupees,
        )
        eligible_restaurant_ids = {dish.restaurant_id for dish in eligible_dishes}
        matching_restaurants = filter_restaurants(restaurants, city=city, cuisine=cuisine)
        return [
            restaurant
            for restaurant in matching_restaurants
            if restaurant.id in eligible_restaurant_ids
        ]

    def get_menu(
        self,
        restaurant_id: str,
        *,
        diet: DietaryPreference | None = None,
        excluded_allergens: Iterable[str] = (),
        jain_only: bool = False,
        spice_min: int | None = None,
        spice_max: int | None = None,
        max_price_rupees: int | None = None,
    ) -> list[Dish]:
        """Return a restaurant's dishes after applying requested constraints.

        Menu discovery is allowed for a closed restaurant. Callers must use
        ``validate_orderable_restaurant`` before order-sensitive operations.
        """
        if not isinstance(restaurant_id, str) or not restaurant_id.strip():
            raise ValueError("restaurant_id must be a non-empty string")
        restaurants, dishes = self.repository.load_catalog()
        restaurant_key = restaurant_id.strip()
        if not any(restaurant.id == restaurant_key for restaurant in restaurants):
            raise CatalogItemNotFoundError(f"Restaurant not found: {restaurant_key}")
        restaurant_dishes = [dish for dish in dishes if dish.restaurant_id == restaurant_key]
        return filter_dishes(
            restaurant_dishes,
            diet=diet,
            excluded_allergens=excluded_allergens,
            jain_only=jain_only,
            spice_min=spice_min,
            spice_max=spice_max,
            max_price_rupees=max_price_rupees,
        )

    def validate_orderable_restaurant(self, restaurant_id: str) -> Restaurant:
        """Return a restaurant only if it exists and its dataset status is open."""
        restaurant = self._get_restaurant(restaurant_id)
        ensure_restaurant_is_open(restaurant)
        return restaurant

    def get_dish(self, dish_id: str) -> Dish:
        """Return a known dish or raise ``CatalogItemNotFoundError``."""
        return self._get_dish(dish_id)

    def calculate_dish_total(self, dish_id: str, quantity: int = 1) -> int:
        """Calculate a validated line total for a known dish."""
        return calculate_total(self._get_dish(dish_id), quantity)

    def calculate_dish_eta(self, dish_id: str, travel_minutes: int | None = None) -> int | None:
        """Calculate dish ETA only when a valid travel-time value is supplied."""
        return calculate_eta_minutes(self._get_dish(dish_id), travel_minutes)

    def _get_restaurant(self, restaurant_id: str) -> Restaurant:
        if not isinstance(restaurant_id, str) or not restaurant_id.strip():
            raise ValueError("restaurant_id must be a non-empty string")
        restaurant_key = restaurant_id.strip()
        for restaurant in self.repository.load_restaurants():
            if restaurant.id == restaurant_key:
                return restaurant
        raise CatalogItemNotFoundError(f"Restaurant not found: {restaurant_key}")

    def _get_dish(self, dish_id: str) -> Dish:
        if not isinstance(dish_id, str) or not dish_id.strip():
            raise ValueError("dish_id must be a non-empty string")
        dish_key = dish_id.strip()
        for dish in self.repository.load_dishes():
            if dish.id == dish_key:
                return dish
        raise CatalogItemNotFoundError(f"Dish not found: {dish_key}")
