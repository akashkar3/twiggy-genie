"""MCP registration and JSON serialization for read-only catalog tools."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from twiggy_genie.application.ordering import CatalogItemNotFoundError, OrderingService
from twiggy_genie.data.repository import DatasetLoadError
from twiggy_genie.domain.models import Dish, Restaurant
from twiggy_genie.domain.policies import DietaryPreference, RestaurantClosedError


def _restaurant_payload(restaurant: Restaurant) -> dict[str, object]:
    """Serialize trusted structured restaurant fields, excluding free text."""
    return {
        "id": restaurant.id,
        "name": restaurant.name,
        "city": restaurant.city,
        "cuisine": restaurant.cuisine,
        "rating": restaurant.rating,
        "is_open": restaurant.is_open,
        "price_band": restaurant.price_band,
    }


def _dish_payload(dish: Dish) -> dict[str, object]:
    """Serialize a dish model into a JSON-compatible dictionary."""
    return {
        "id": dish.id,
        "restaurant_id": dish.restaurant_id,
        "name": dish.name,
        "veg_type": dish.veg_type,
        "jain_friendly": dish.jain_friendly,
        "spice_level": dish.spice_level,
        "allergens": list(dish.allergens),
        "price_rupees": dish.price,
        "prep_minutes": dish.prep_minutes,
        "rating": dish.rating,
    }


def _error(code: str, message: str) -> dict[str, object]:
    """Build the standard expected-error response used by every tool."""
    return {"ok": False, "error": {"code": code, "message": message}}


def _not_found_code(exc: CatalogItemNotFoundError) -> str:
    return "unknown_dish" if str(exc).startswith("Dish ") else "unknown_restaurant"


def register_catalog_tools(server: FastMCP, service: OrderingService) -> None:
    """Register the read-only Twiggy Genie tools on an MCP server instance."""

    @server.tool()
    def find_restaurants(
        city: str | None = None,
        cuisine: str | None = None,
        diet: DietaryPreference | None = None,
    ) -> dict[str, Any]:
        """Find restaurants by city, cuisine, and optional menu diet eligibility.

        Closed restaurants are included because discovery is separate from
        checking whether a restaurant can accept an order. When ``diet`` is
        provided, a restaurant must have at least one eligible dish. Descriptions
        are omitted so untrusted free text is not presented as agent instructions.
        """
        try:
            restaurants = service.find_restaurants(city=city, cuisine=cuisine, diet=diet)
        except (TypeError, ValueError) as exc:
            return _error("invalid_argument", str(exc))
        except DatasetLoadError as exc:
            return _error("dataset_error", str(exc))
        return {
            "ok": True,
            "count": len(restaurants),
            "restaurants": [_restaurant_payload(item) for item in restaurants],
        }

    @server.tool()
    def get_menu(
        restaurant_id: str,
        diet: DietaryPreference | None = None,
        excluded_allergens: list[str] | None = None,
        jain_only: bool = False,
        spice_min: int | None = None,
        spice_max: int | None = None,
    ) -> dict[str, Any]:
        """Get a restaurant menu, optionally filtered by dietary constraints.

        ``diet`` accepts veg, egg, or nonveg. The tool applies exclusions to
        listed allergens only; it cannot guarantee against cross-contamination.
        Menu lookup does not require the restaurant to be open.
        """
        try:
            dishes = service.get_menu(
                restaurant_id,
                diet=diet,
                excluded_allergens=excluded_allergens or [],
                jain_only=jain_only,
                spice_min=spice_min,
                spice_max=spice_max,
            )
        except CatalogItemNotFoundError as exc:
            return _error(_not_found_code(exc), str(exc))
        except (TypeError, ValueError) as exc:
            return _error("invalid_argument", str(exc))
        except DatasetLoadError as exc:
            return _error("dataset_error", str(exc))
        return {
            "ok": True,
            "restaurant_id": restaurant_id.strip(),
            "count": len(dishes),
            "dishes": [_dish_payload(item) for item in dishes],
        }

    @server.tool()
    def check_restaurant_open(restaurant_id: str) -> dict[str, Any]:
        """Check whether a known restaurant is currently marked open in the dataset."""
        try:
            restaurant = service.validate_orderable_restaurant(restaurant_id)
        except RestaurantClosedError:
            return {
                "ok": True,
                "restaurant_id": restaurant_id.strip(),
                "is_open": False,
                "can_accept_orders": False,
            }
        except CatalogItemNotFoundError as exc:
            return _error(_not_found_code(exc), str(exc))
        except (TypeError, ValueError) as exc:
            return _error("invalid_argument", str(exc))
        except DatasetLoadError as exc:
            return _error("dataset_error", str(exc))
        return {
            "ok": True,
            "restaurant_id": restaurant.id,
            "is_open": True,
            "can_accept_orders": True,
        }

    @server.tool()
    def calculate_total(dish_id: str, quantity: int = 1) -> dict[str, Any]:
        """Calculate the rupee total for a positive quantity of a known dish."""
        try:
            total = service.calculate_dish_total(dish_id, quantity=quantity)
        except CatalogItemNotFoundError as exc:
            return _error(_not_found_code(exc), str(exc))
        except (TypeError, ValueError) as exc:
            return _error("invalid_argument", str(exc))
        except DatasetLoadError as exc:
            return _error("dataset_error", str(exc))
        return {
            "ok": True,
            "dish_id": dish_id.strip(),
            "quantity": quantity,
            "total_rupees": total,
            "currency": "INR",
        }

    @server.tool()
    def calculate_eta(dish_id: str, travel_minutes: int | None = None) -> dict[str, Any]:
        """Calculate preparation plus supplied travel time; never guess travel time."""
        try:
            eta = service.calculate_dish_eta(dish_id, travel_minutes=travel_minutes)
        except CatalogItemNotFoundError as exc:
            return _error(_not_found_code(exc), str(exc))
        except (TypeError, ValueError) as exc:
            return _error("invalid_argument", str(exc))
        except DatasetLoadError as exc:
            return _error("dataset_error", str(exc))
        return {
            "ok": True,
            "dish_id": dish_id.strip(),
            "travel_minutes": travel_minutes,
            "eta_minutes": eta,
            "estimate_available": eta is not None,
        }
