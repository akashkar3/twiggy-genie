"""Authenticated REST endpoints for persistent order management."""

from __future__ import annotations

from typing import Annotated, NoReturn
from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, Path, status
from pydantic import ValidationError
from sqlalchemy.orm import Session

from twiggy_genie.api.dependencies import get_authenticated_principal
from twiggy_genie.api.routes.catalog import get_ordering_service
from twiggy_genie.application.auth import AuthenticatedPrincipal
from twiggy_genie.application.order_management import (
    CartAlreadyCheckedOutError,
    ConfirmationCartChangedError,
    ConfirmationExpiredError,
    ConfirmationNotFoundError,
    ConfirmationOwnershipError,
    ConfirmationUsedError,
    DeliveryAddressRequiredError,
    EmptyCartError,
    HighValueConfirmationRequiredError,
    InvalidOrderTransitionError,
    OrderDietaryRestrictionError,
    OrderNotFoundError,
    OrderOwnershipError,
    OrderSummary,
    PersistentOrderService,
)
from twiggy_genie.application.ordering import CatalogItemNotFoundError, OrderingService
from twiggy_genie.data.repository import DatasetLoadError
from twiggy_genie.db.models import UserProfile
from twiggy_genie.db.session import get_db_session
from twiggy_genie.domain.policies import RestaurantClosedError
from twiggy_genie.schemas.order import (
    OrderCreate,
    OrderItemResponse,
    OrderListResponse,
    OrderPreviewRequest,
    OrderPreviewResponse,
    OrderResponse,
    OrderTrackResponse,
)

router = APIRouter(prefix="/api/orders", tags=["orders"])


def get_persistent_order_service(
    session: Annotated[Session, Depends(get_db_session)],
    ordering_service: Annotated[OrderingService, Depends(get_ordering_service)],
) -> PersistentOrderService:
    return PersistentOrderService(session, ordering_service)


def _profile_for_user(session: Session, principal: AuthenticatedPrincipal) -> UserProfile:
    profile = session.get(UserProfile, principal.user_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Authenticated user profile not found.",
        )
    return profile


def _order_response(summary: OrderSummary) -> OrderResponse:
    return OrderResponse(
        order_id=summary.order_id,
        restaurant_id=summary.restaurant_id,
        status=summary.status,
        items=[
            OrderItemResponse(
                dish_id=item.dish_id,
                dish_name=item.dish_name,
                quantity=item.quantity,
                unit_price_rupees=item.unit_price_rupees,
                line_total_rupees=item.line_total_rupees,
            )
            for item in summary.items
        ],
        total_rupees=summary.total_rupees,
        delivery_address=summary.delivery_address,
        created_at=summary.created_at,
        updated_at=summary.updated_at,
    )


def _raise_order_error(exc: Exception) -> NoReturn:
    if isinstance(exc, (OrderNotFoundError, CatalogItemNotFoundError)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if isinstance(exc, OrderOwnershipError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Order not found."
        ) from exc
    if isinstance(exc, DatasetLoadError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Catalog data is temporarily unavailable.",
        ) from exc
    if isinstance(exc, RestaurantClosedError):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if isinstance(exc, InvalidOrderTransitionError):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if isinstance(exc, (EmptyCartError, CartAlreadyCheckedOutError)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if isinstance(exc, (OrderDietaryRestrictionError, DeliveryAddressRequiredError)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    if isinstance(exc, (ValidationError, TypeError, ValueError)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The order request is invalid.",
        ) from exc
    if isinstance(exc, (ConfirmationNotFoundError, ConfirmationOwnershipError)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Order confirmation not found."
        ) from exc
    if isinstance(exc, ConfirmationExpiredError):
        raise HTTPException(status_code=status.HTTP_410_GONE, detail=str(exc)) from exc
    if isinstance(exc, (ConfirmationUsedError, ConfirmationCartChangedError)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if isinstance(exc, HighValueConfirmationRequiredError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    raise exc


@router.post("/preview", response_model=OrderPreviewResponse)
def preview_order(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentOrderService, Depends(get_persistent_order_service)],
    request: Annotated[OrderPreviewRequest | None, Body()] = None,
) -> OrderPreviewResponse:
    """Create a server-bound preview, with separate explicit high-value consent."""
    try:
        profile = _profile_for_user(session, principal)
        high_value_confirmed = request.high_value_confirmed if request is not None else False
        preview = service.preview_order(
            principal.user_id,
            profile,
            high_value_confirmed=high_value_confirmed,
        )
        session.commit()
        return OrderPreviewResponse(
            confirmation_id=preview.confirmation_id,
            cart_id=preview.cart_id,
            restaurant_id=preview.restaurant_id,
            items=[
                OrderItemResponse(
                    dish_id=item.dish_id,
                    dish_name=item.dish_name,
                    quantity=item.quantity,
                    unit_price_rupees=item.unit_price_rupees,
                    line_total_rupees=item.line_total_rupees,
                )
                for item in preview.items
            ],
            total_rupees=preview.total_rupees,
            delivery_address=preview.delivery_address,
            expires_at=preview.expires_at,
            high_value_confirmation_required=preview.high_value_confirmation_required,
            high_value_confirmed=preview.high_value_confirmed,
            default_budget_rupees=preview.default_budget_rupees,
            exceeds_default_budget=preview.exceeds_default_budget,
        )
    except Exception as exc:  # noqa: BLE001
        session.rollback()
        _raise_order_error(exc)


@router.post("", response_model=OrderResponse, status_code=status.HTTP_201_CREATED)
def create_order(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentOrderService, Depends(get_persistent_order_service)],
    request: Annotated[OrderCreate | None, Body()] = None,
) -> OrderResponse:
    """Create an order only from the authenticated user's active persistent cart."""
    try:
        profile = _profile_for_user(session, principal)
        if request is not None and request.confirmation_id:
            confirmation_id = UUID(request.confirmation_id)
            order = service.place_confirmed_order(
                principal.user_id,
                profile,
                confirmation_id,
            )
        else:
            order = service.create_order(principal.user_id, profile)
        summary = service.summarize(order)
        session.commit()
        return _order_response(summary)
    except (
        DatasetLoadError,
        CatalogItemNotFoundError,
        OrderNotFoundError,
        OrderOwnershipError,
        ValidationError,
        TypeError,
        ValueError,
        ConfirmationNotFoundError,
        ConfirmationOwnershipError,
        ConfirmationExpiredError,
        ConfirmationUsedError,
        ConfirmationCartChangedError,
        HighValueConfirmationRequiredError,
    ) as exc:
        session.rollback()
        _raise_order_error(exc)


@router.get("", response_model=OrderListResponse)
def list_orders(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentOrderService, Depends(get_persistent_order_service)],
) -> OrderListResponse:
    try:
        orders = service.list_orders(principal.user_id)
        return OrderListResponse(
            orders=[_order_response(service.summarize(order)) for order in orders]
        )
    except (
        DatasetLoadError,
        CatalogItemNotFoundError,
        OrderNotFoundError,
        OrderOwnershipError,
        ValidationError,
        TypeError,
        ValueError,
    ) as exc:
        session.rollback()
        _raise_order_error(exc)


@router.get("/{order_id}", response_model=OrderResponse)
def get_order(
    order_id: Annotated[UUID, Path()],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentOrderService, Depends(get_persistent_order_service)],
) -> OrderResponse:
    try:
        order = service.get_order(principal.user_id, order_id)
        return _order_response(service.summarize(order))
    except (OrderNotFoundError, OrderOwnershipError) as exc:
        session.rollback()
        _raise_order_error(exc)


@router.get("/{order_id}/track", response_model=OrderTrackResponse)
def track_order(
    order_id: Annotated[UUID, Path()],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentOrderService, Depends(get_persistent_order_service)],
) -> OrderTrackResponse:
    try:
        order = service.get_order(principal.user_id, order_id)
        return OrderTrackResponse(
            order_id=str(order.id),
            status=order.status,
            updated_at=order.updated_at,
        )
    except (OrderNotFoundError, OrderOwnershipError) as exc:
        session.rollback()
        _raise_order_error(exc)


@router.post("/{order_id}/cancel", response_model=OrderResponse)
def cancel_order(
    order_id: Annotated[UUID, Path()],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_authenticated_principal)],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[PersistentOrderService, Depends(get_persistent_order_service)],
) -> OrderResponse:
    try:
        order = service.cancel_order(principal.user_id, order_id)
        response = _order_response(service.summarize(order))
        session.commit()
        return response
    except (OrderNotFoundError, OrderOwnershipError, InvalidOrderTransitionError) as exc:
        session.rollback()
        _raise_order_error(exc)
