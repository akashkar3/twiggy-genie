"""Authenticated REST endpoints for restaurant discovery and menus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from twiggy_genie.api.dependencies import get_authenticated_principal
from twiggy_genie.application.auth import AuthenticatedPrincipal
from twiggy_genie.application.ordering import CatalogItemNotFoundError, OrderingService
from twiggy_genie.data.repository import DatasetLoadError
from twiggy_genie.db.models import UserProfile
from twiggy_genie.db.session import get_db_session
from twiggy_genie.domain.models import Dish, Restaurant
from twiggy_genie.domain.policies import (
    DietaryPreference,
    resolve_profile_policy,
    validate_profile_allergens,
)
from twiggy_genie.schemas.catalog import (
    CatalogDiet,
    DishEtaResponse,
    DishSummary,
    MenuResponse,
    RestaurantListResponse,
    RestaurantSummary,
)

router = APIRouter(tags=["catalog"])


@dataclass(frozen=True)
class CatalogFilters:
    """Effective restrictions after profile and request filters are combined."""

    diet: DietaryPreference
    excluded_allergens: tuple[str, ...]
    jain_only: bool
    max_price_rupees: int | None


def resolve_catalog_filters(
    profile: UserProfile,
    *,
    requested_diet: CatalogDiet | None = None,
    requested_excluded_allergens: list[str] | None = None,
    requested_jain_only: bool = False,
    max_price_rupees: int | None = None,
) -> CatalogFilters:
    """Combine query filters with a profile without allowing profile relaxation."""
    profile_diet, profile_jain_only = resolve_profile_policy(profile.diet)
    effective_diet = profile_diet
    effective_jain = profile_jain_only
    if requested_diet is not None:
        effective_diet, requested_jain = resolve_profile_policy(
            profile.diet,
            requested_diet=requested_diet,
        )
        effective_jain = profile_jain_only or requested_jain
    else:
        effective_jain = profile_jain_only

    profile_allergens = validate_profile_allergens(profile.allergens)
    requested_allergens = tuple(requested_excluded_allergens or ())
    return CatalogFilters(
        diet=effective_diet,
        excluded_allergens=profile_allergens + requested_allergens,
        jain_only=effective_jain or requested_jain_only,
        max_price_rupees=max_price_rupees,
    )


def get_ordering_service() -> OrderingService:
    """Provide the stateless dataset-backed workflow service to API routes."""
    return OrderingService()


def _profile_for_user(session: Session, principal: AuthenticatedPrincipal) -> UserProfile:
    profile = session.get(UserProfile, principal.user_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Authenticated user profile not found.",
        )
    return profile


def _check_requested_city(profile_city: str, requested_city: str | None) -> str:
    if requested_city is None:
        return profile_city
    if not requested_city.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="city must be a non-empty string.",
        )
    if requested_city.strip().casefold() != profile_city.strip().casefold():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="city filter cannot differ from the authenticated profile city.",
        )
    return profile_city


def _restaurant_summary(restaurant: Restaurant) -> RestaurantSummary:
    return RestaurantSummary(
        id=restaurant.id,
        name=restaurant.name,
        city=restaurant.city,
        cuisine=restaurant.cuisine,
        rating=restaurant.rating,
        is_open=restaurant.is_open,
        price_band=restaurant.price_band,
    )


def _dish_summary(dish: Dish) -> DishSummary:
    return DishSummary(
        id=dish.id,
        restaurant_id=dish.restaurant_id,
        name=dish.name,
        veg_type=dish.veg_type,
        jain_friendly=dish.jain_friendly,
        allergens=list(dish.allergens),
        spice_level=dish.spice_level,
        price_rupees=dish.price,
        prep_minutes=dish.prep_minutes,
        rating=dish.rating,
    )


def _raise_catalog_error(exc: Exception) -> NoReturn:
    """Translate expected catalog errors without exposing paths or internals."""
    if isinstance(exc, CatalogItemNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Restaurant not found.",
        ) from exc
    if isinstance(exc, DatasetLoadError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Catalog data is temporarily unavailable.",
        ) from exc
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=str(exc),
    ) from exc


@router.get("/api/restaurants", response_model=RestaurantListResponse)
def list_restaurants(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[OrderingService, Depends(get_ordering_service)],
    city: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    cuisine: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    diet: CatalogDiet | None = None,
    excluded_allergens: Annotated[list[str] | None, Query()] = None,
    jain_only: bool = False,
    max_price_rupees: Annotated[int | None, Query(ge=0)] = None,
) -> RestaurantListResponse:
    """Find eligible restaurants in the authenticated user's profile city.

    A supplied ``max_price_rupees`` requires at least one matching dish at or
    below that per-dish ceiling; it is not a total-order budget.
    """
    profile = _profile_for_user(session, principal)
    effective_city = _check_requested_city(profile.city, city)
    filters = resolve_catalog_filters(
        profile,
        requested_diet=diet,
        requested_excluded_allergens=excluded_allergens,
        requested_jain_only=jain_only,
        max_price_rupees=max_price_rupees,
    )
    try:
        restaurants = service.find_restaurants(
            city=effective_city,
            cuisine=cuisine,
            diet=filters.diet,
            excluded_allergens=filters.excluded_allergens,
            jain_only=filters.jain_only,
            max_price_rupees=filters.max_price_rupees,
        )
    except (CatalogItemNotFoundError, DatasetLoadError, TypeError, ValueError) as exc:
        _raise_catalog_error(exc)

    return RestaurantListResponse(
        count=len(restaurants),
        restaurants=[_restaurant_summary(restaurant) for restaurant in restaurants],
    )


@router.get(
    "/api/restaurants/{restaurant_id}/menu",
    response_model=MenuResponse,
)
def get_restaurant_menu(
    restaurant_id: str,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[OrderingService, Depends(get_ordering_service)],
    diet: CatalogDiet | None = None,
    excluded_allergens: Annotated[list[str] | None, Query()] = None,
    jain_only: bool = False,
    spice_min: Annotated[int | None, Query(ge=0, le=5)] = None,
    spice_max: Annotated[int | None, Query(ge=0, le=5)] = None,
    max_price_rupees: Annotated[int | None, Query(ge=0)] = None,
) -> MenuResponse:
    """Return a filtered menu, including when the restaurant is closed.

    ``max_price_rupees`` filters individual dish prices, not total-order cost.
    """
    profile = _profile_for_user(session, principal)
    filters = resolve_catalog_filters(
        profile,
        requested_diet=diet,
        requested_excluded_allergens=excluded_allergens,
        requested_jain_only=jain_only,
        max_price_rupees=max_price_rupees,
    )
    try:
        allowed_restaurants = service.find_restaurants(city=profile.city)
        if not any(restaurant.id == restaurant_id.strip() for restaurant in allowed_restaurants):
            raise CatalogItemNotFoundError("Restaurant not found")
        dishes = service.get_menu(
            restaurant_id,
            diet=filters.diet,
            excluded_allergens=filters.excluded_allergens,
            jain_only=filters.jain_only,
            spice_min=spice_min,
            spice_max=spice_max,
            max_price_rupees=filters.max_price_rupees,
        )
    except (CatalogItemNotFoundError, DatasetLoadError, TypeError, ValueError) as exc:
        _raise_catalog_error(exc)

    return MenuResponse(
        restaurant_id=restaurant_id.strip(),
        count=len(dishes),
        dishes=[_dish_summary(dish) for dish in dishes],
    )


@router.get("/api/dishes/{dish_id}/eta", response_model=DishEtaResponse)
def get_dish_eta(
    dish_id: str,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[OrderingService, Depends(get_ordering_service)],
    travel_minutes: Annotated[int | None, Query(ge=0)] = None,
) -> DishEtaResponse:
    """Return dish prep time plus optional supplied travel minutes; never invent travel time."""
    profile = _profile_for_user(session, principal)
    try:
        dish = service.get_dish(dish_id)
        allowed_restaurants = service.find_restaurants(city=profile.city)
        if not any(restaurant.id == dish.restaurant_id for restaurant in allowed_restaurants):
            raise CatalogItemNotFoundError("Dish not found.")
        eta = service.calculate_dish_eta(dish.id, travel_minutes=travel_minutes)
    except CatalogItemNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dish not found.",
        ) from exc
    except (DatasetLoadError, TypeError, ValueError) as exc:
        _raise_catalog_error(exc)

    return DishEtaResponse(
        dish_id=dish.id,
        prep_minutes=dish.prep_minutes,
        travel_minutes=travel_minutes,
        eta_minutes=eta,
        estimate_available=eta is not None,
    )
