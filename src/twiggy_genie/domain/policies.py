"""Pure, deterministic rules for filtering and validating food choices."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from twiggy_genie.domain.models import Dish, Restaurant

DietaryPreference = Literal["veg", "egg", "nonveg"]
_ALLOWED_TYPES: dict[str, frozenset[str]] = {
    "veg": frozenset({"veg"}),
    "egg": frozenset({"veg", "egg"}),
    "nonveg": frozenset({"veg", "egg", "nonveg"}),
}


class RestaurantClosedError(ValueError):
    """Raised when an operation requiring an open restaurant sees a closed one."""


class SafetyMetadataError(ValueError):
    """Raised when dietary or allergen safety metadata cannot be established."""


def _normalized_text(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip().casefold()


def _validate_optional_spice_level(value: int | None, *, field_name: str) -> None:
    if value is not None and (type(value) is not int or not 0 <= value <= 5):
        raise ValueError(f"{field_name} must be an integer between 0 and 5")


def filter_dishes(
    dishes: Iterable[Dish],
    *,
    diet: DietaryPreference | None = None,
    excluded_allergens: Iterable[str] = (),
    jain_only: bool = False,
    spice_min: int | None = None,
    spice_max: int | None = None,
    max_price_rupees: int | None = None,
) -> list[Dish]:
    """Apply dietary, allergen, Jain, and spice restrictions to dishes.

    ``max_price_rupees`` is a per-dish ceiling, not a total-order budget.
    Missing allergen lists are treated as empty by the ``Dish`` model. This
    reflects only listed data and does not make a cross-contamination claim.
    Results retain the input order and the original dish objects/IDs.
    """
    if diet is not None and (not isinstance(diet, str) or diet not in _ALLOWED_TYPES):
        raise ValueError("diet must be one of: veg, egg, nonveg")
    if type(jain_only) is not bool:
        raise ValueError("jain_only must be a boolean")
    _validate_optional_spice_level(spice_min, field_name="spice_min")
    _validate_optional_spice_level(spice_max, field_name="spice_max")
    if max_price_rupees is not None and (type(max_price_rupees) is not int or max_price_rupees < 0):
        raise ValueError("max_price_rupees must be a non-negative integer")
    if spice_min is not None and spice_max is not None and spice_min > spice_max:
        raise ValueError("spice_min cannot be greater than spice_max")

    if isinstance(excluded_allergens, str):
        raise TypeError("excluded_allergens must be an iterable of allergen names")
    excluded = {
        _normalized_text(allergen, field_name="excluded allergen")
        for allergen in excluded_allergens
    }

    results: list[Dish] = []
    for dish in dishes:
        if not isinstance(dish, Dish):
            raise SafetyMetadataError("Catalog safety metadata is malformed.")
        dish_allergens = getattr(dish, "allergens", None)
        if dish_allergens is None:
            raise SafetyMetadataError("Dish allergen metadata is missing.")
        if isinstance(dish_allergens, str) or not isinstance(
            dish_allergens, (list, tuple, set, frozenset)
        ):
            raise SafetyMetadataError("Dish allergen metadata is malformed.")
        normalized_dish_allergens: set[str] = set()
        for allergen in dish_allergens:
            normalized_dish_allergens.add(_normalized_text(allergen, field_name="dish allergen"))
        if diet is not None and dish.veg_type not in _ALLOWED_TYPES[diet]:
            continue
        if excluded.intersection(normalized_dish_allergens):
            continue
        if jain_only and (dish.veg_type != "veg" or not dish.jain_friendly):
            continue
        if spice_min is not None and dish.spice_level < spice_min:
            continue
        if spice_max is not None and dish.spice_level > spice_max:
            continue
        if max_price_rupees is not None and dish.price > max_price_rupees:
            continue
        results.append(dish)
    return results


def filter_restaurants(
    restaurants: Iterable[Restaurant], *, city: str | None = None, cuisine: str | None = None
) -> list[Restaurant]:
    """Filter restaurants by case-insensitive exact city and cuisine matches.

    Restaurant openness is intentionally not considered during discovery.
    """
    city_key = _normalized_text(city, field_name="city") if city is not None else None
    cuisine_key = _normalized_text(cuisine, field_name="cuisine") if cuisine is not None else None

    results: list[Restaurant] = []
    for restaurant in restaurants:
        if not isinstance(restaurant, Restaurant):
            raise TypeError("restaurants must contain only Restaurant instances")
        if city_key is not None and restaurant.city.strip().casefold() != city_key:
            continue
        if cuisine_key is not None and restaurant.cuisine.strip().casefold() != cuisine_key:
            continue
        results.append(restaurant)
    return results


def ensure_restaurant_is_open(restaurant: Restaurant) -> None:
    """Raise ``RestaurantClosedError`` when the restaurant cannot take orders."""
    if not isinstance(restaurant, Restaurant):
        raise TypeError("restaurant must be a Restaurant instance")
    if not restaurant.is_open:
        raise RestaurantClosedError(f"Restaurant {restaurant.id} is closed and cannot take orders")


def calculate_total(dish: Dish, quantity: int = 1) -> int:
    """Return a line total in rupees after validating price and quantity."""
    if not isinstance(dish, Dish):
        raise TypeError("dish must be a Dish instance")
    if type(dish.price) is not int or dish.price < 0:
        raise ValueError("dish price must be a non-negative integer number of rupees")
    if type(quantity) is not int or quantity < 1:
        raise ValueError("quantity must be a positive integer")
    return dish.price * quantity


def calculate_eta_minutes(dish: Dish, travel_minutes: int | None = None) -> int | None:
    """Return prep plus supplied travel minutes, or ``None`` if travel is unknown.

    No travel duration is inferred from coordinates. When a caller has no
    supported travel-time estimate, the honest result is ``None``.
    """
    if not isinstance(dish, Dish):
        raise TypeError("dish must be a Dish instance")
    if type(dish.prep_minutes) is not int or dish.prep_minutes < 0:
        raise ValueError("prep_minutes must be a non-negative integer")
    if travel_minutes is None:
        return None
    if type(travel_minutes) is not int or travel_minutes < 0:
        raise ValueError("travel_minutes must be a non-negative integer")
    return dish.prep_minutes + travel_minutes


def evaluate_budget_status(
    total_rupees: int,
    default_budget_rupees: int | None,
) -> tuple[int | None, bool]:
    """Evaluate a soft default-budget recommendation without blocking orders.

    Returns ``(default_budget_rupees, exceeds_default_budget)``. Mandatory
    high-value confirmation remains completely independent of user budgets.
    """
    if type(total_rupees) is not int or total_rupees < 0:
        raise ValueError("total_rupees must be a non-negative integer")
    if default_budget_rupees is not None and (
        type(default_budget_rupees) is not int or default_budget_rupees < 0
    ):
        raise ValueError("default_budget_rupees must be a non-negative integer")
    exceeds = default_budget_rupees is not None and total_rupees > default_budget_rupees
    return default_budget_rupees, exceeds


def validate_profile_allergens(allergens: object) -> tuple[str, ...]:
    """Return normalized profile allergens or reject malformed safety metadata."""
    if isinstance(allergens, str) or not isinstance(allergens, (list, tuple, set, frozenset)):
        raise SafetyMetadataError("Profile allergen metadata is malformed.")
    normalized: list[str] = []
    for allergen in allergens:
        if not isinstance(allergen, str) or not allergen.strip():
            raise SafetyMetadataError("Profile allergen metadata is malformed.")
        normalized.append(allergen.strip().casefold())
    return tuple(dict.fromkeys(normalized))


def resolve_profile_policy(
    profile_diet: str,
    *,
    requested_diet: str | None = None,
) -> tuple[DietaryPreference, bool]:
    """Resolve authoritative profile restrictions without later prompt relaxation."""
    profile_mapping = {
        "veg": ("veg", False),
        "eggetarian": ("egg", False),
        "egg": ("egg", False),
        "nonveg": ("nonveg", False),
        "jain": ("veg", True),
    }
    if profile_diet not in profile_mapping:
        raise SafetyMetadataError("Profile diet metadata is malformed.")
    profile_policy = profile_mapping[profile_diet]
    if requested_diet is None:
        return profile_policy
    if requested_diet not in profile_mapping:
        raise SafetyMetadataError("Diet filter metadata is malformed.")
    requested_policy = profile_mapping[requested_diet]
    rank = {"veg": 0, "egg": 1, "nonveg": 2}
    effective_diet = min(
        (profile_policy[0], requested_policy[0]),
        key=lambda value: rank[value],
    )
    effective_jain = profile_policy[1] or requested_policy[1]
    return effective_diet, effective_jain
