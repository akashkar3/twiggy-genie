"""Authenticated REST endpoints for the user's persistent active cart."""

from __future__ import annotations

from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Path, status
from pydantic import ValidationError
from sqlalchemy.orm import Session

from twiggy_genie.api.dependencies import get_authenticated_principal
from twiggy_genie.api.routes.catalog import get_ordering_service
from twiggy_genie.application.auth import AuthenticatedPrincipal
from twiggy_genie.application.ordering import CatalogItemNotFoundError, OrderingService
from twiggy_genie.application.persistent_cart import (
    ActiveCartNotFoundError,
    CartDietaryRestrictionError,
    CartRestaurantConflictError,
    CartSummary,
    PersistentCartItemNotFoundError,
    PersistentCartService,
)
from twiggy_genie.data.repository import DatasetLoadError
from twiggy_genie.db.commerce_models import Cart
from twiggy_genie.db.models import UserProfile
from twiggy_genie.db.session import get_db_session
from twiggy_genie.domain.policies import RestaurantClosedError
from twiggy_genie.schemas.cart import (
    CartItemCreate,
    CartItemQuantityUpdate,
    CartLineResponse,
    CartResponse,
)

router = APIRouter(prefix="/api/cart", tags=["cart"])


def get_persistent_cart_service(
    session: Annotated[Session, Depends(get_db_session)],
    ordering_service: Annotated[OrderingService, Depends(get_ordering_service)],
) -> PersistentCartService:
    """Create a request-scoped cart workflow over the shared request session."""
    return PersistentCartService(session, ordering_service)


def _profile_for_user(session: Session, principal: AuthenticatedPrincipal) -> UserProfile:
    profile = session.get(UserProfile, principal.user_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Authenticated user profile not found.",
        )
    return profile


def _cart_response(summary: CartSummary) -> CartResponse:
    return CartResponse(
        cart_id=summary.cart_id,
        restaurant_id=summary.restaurant_id,
        status="active",
        items=[
            CartLineResponse(
                dish_id=line.dish_id,
                dish_name=line.dish_name,
                quantity=line.quantity,
                unit_price_rupees=line.unit_price_rupees,
                line_total_rupees=line.line_total_rupees,
            )
            for line in summary.items
        ],
        subtotal_rupees=summary.subtotal_rupees,
        default_budget_rupees=summary.default_budget_rupees,
        exceeds_default_budget=summary.exceeds_default_budget,
    )


def _finish_operation(
    session: Session,
    service: PersistentCartService,
    cart: Cart,
    *,
    profile: UserProfile | None = None,
) -> CartResponse:
    response = _cart_response(service.summarize(cart, profile=profile))
    session.commit()
    return response


def _raise_cart_error(exc: Exception) -> NoReturn:
    """Map expected cart failures to safe client-facing responses."""
    if isinstance(exc, (ActiveCartNotFoundError, PersistentCartItemNotFoundError)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if isinstance(exc, CatalogItemNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Dish or restaurant not found."
        ) from exc
    if isinstance(exc, DatasetLoadError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Catalog data is temporarily unavailable.",
        ) from exc
    if isinstance(exc, (RestaurantClosedError, CartRestaurantConflictError)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if isinstance(exc, CartDietaryRestrictionError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    if isinstance(exc, (ValidationError, TypeError, ValueError)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The cart request is invalid.",
        ) from exc
    raise exc


@router.post("", response_model=CartResponse)
def create_or_get_cart(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentCartService, Depends(get_persistent_cart_service)],
) -> CartResponse:
    """Return the user's active cart, creating it if necessary."""
    try:
        profile = _profile_for_user(session, principal)
        cart = service.get_active_cart(principal.user_id, create=True)
        return _finish_operation(session, service, cart, profile=profile)
    except (
        ActiveCartNotFoundError,
        CatalogItemNotFoundError,
        DatasetLoadError,
        ValidationError,
        TypeError,
        ValueError,
    ) as exc:
        session.rollback()
        _raise_cart_error(exc)


@router.get("", response_model=CartResponse)
def get_cart(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentCartService, Depends(get_persistent_cart_service)],
) -> CartResponse:
    """Return the authenticated user's active cart."""
    try:
        profile = _profile_for_user(session, principal)
        cart = service.get_active_cart(principal.user_id)
        return _cart_response(service.summarize(cart, profile=profile))
    except (
        ActiveCartNotFoundError,
        CatalogItemNotFoundError,
        DatasetLoadError,
        CartRestaurantConflictError,
        ValidationError,
        TypeError,
        ValueError,
    ) as exc:
        session.rollback()
        _raise_cart_error(exc)


@router.post("/items", response_model=CartResponse)
def add_cart_item(
    request: CartItemCreate,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentCartService, Depends(get_persistent_cart_service)],
) -> CartResponse:
    """Add a catalog dish using only its ID and a validated quantity."""
    try:
        profile = _profile_for_user(session, principal)
        cart = service.add_item(principal.user_id, profile, request.dish_id, request.quantity)
        return _finish_operation(session, service, cart, profile=profile)
    except (
        ActiveCartNotFoundError,
        PersistentCartItemNotFoundError,
        CartRestaurantConflictError,
        CartDietaryRestrictionError,
        RestaurantClosedError,
        CatalogItemNotFoundError,
        DatasetLoadError,
        ValidationError,
        TypeError,
        ValueError,
    ) as exc:
        session.rollback()
        _raise_cart_error(exc)


@router.patch("/items/{dish_id}", response_model=CartResponse)
def update_cart_item(
    request: CartItemQuantityUpdate,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentCartService, Depends(get_persistent_cart_service)],
    dish_id: Annotated[str, Path(min_length=1, max_length=64)],
) -> CartResponse:
    """Replace the quantity of a cart item after checking current eligibility."""
    try:
        profile = _profile_for_user(session, principal)
        cart = service.update_item(principal.user_id, profile, dish_id, request.quantity)
        return _finish_operation(session, service, cart, profile=profile)
    except (
        ActiveCartNotFoundError,
        PersistentCartItemNotFoundError,
        CartRestaurantConflictError,
        CartDietaryRestrictionError,
        RestaurantClosedError,
        CatalogItemNotFoundError,
        DatasetLoadError,
        ValidationError,
        TypeError,
        ValueError,
    ) as exc:
        session.rollback()
        _raise_cart_error(exc)


@router.delete("/items/{dish_id}", response_model=CartResponse)
def remove_cart_item(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentCartService, Depends(get_persistent_cart_service)],
    dish_id: Annotated[str, Path(min_length=1, max_length=64)],
) -> CartResponse:
    """Remove a cart item without requiring its restaurant to still be open."""
    try:
        profile = _profile_for_user(session, principal)
        cart = service.remove_item(principal.user_id, dish_id)
        return _finish_operation(session, service, cart, profile=profile)
    except (
        ActiveCartNotFoundError,
        PersistentCartItemNotFoundError,
        CartRestaurantConflictError,
        CatalogItemNotFoundError,
        DatasetLoadError,
        ValidationError,
        TypeError,
        ValueError,
    ) as exc:
        session.rollback()
        _raise_cart_error(exc)


@router.delete("", response_model=CartResponse)
def clear_cart(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentCartService, Depends(get_persistent_cart_service)],
) -> CartResponse:
    """Remove every item from the authenticated user's active cart."""
    try:
        profile = _profile_for_user(session, principal)
        cart = service.clear_cart(principal.user_id)
        return _finish_operation(session, service, cart, profile=profile)
    except (
        ActiveCartNotFoundError,
        CatalogItemNotFoundError,
        DatasetLoadError,
        CartRestaurantConflictError,
        ValidationError,
        TypeError,
        ValueError,
    ) as exc:
        session.rollback()
        _raise_cart_error(exc)
