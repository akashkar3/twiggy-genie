"""Persistent order creation and lifecycle workflows."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import ClassVar
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from twiggy_genie.application.ordering import OrderingService
from twiggy_genie.db.commerce_models import Cart, Order, OrderConfirmation, OrderItem
from twiggy_genie.db.models import UserProfile
from twiggy_genie.domain.policies import (
    evaluate_budget_status,
    filter_dishes,
    resolve_profile_policy,
    validate_profile_allergens,
)

HIGH_VALUE_ORDER_THRESHOLD_RUPEES = 2000


def requires_high_value_confirmation(total_rupees: int) -> bool:
    """Return whether an authoritative server-calculated total requires extra consent."""
    if type(total_rupees) is not int or total_rupees < 0:
        raise ValueError("Order total must be a non-negative integer.")
    return total_rupees > HIGH_VALUE_ORDER_THRESHOLD_RUPEES


class EmptyCartError(ValueError):
    """Raised when the authenticated user has no active, non-empty cart."""


class CartAlreadyCheckedOutError(ValueError):
    """Raised to prevent reusing a cart that has already produced an order."""


class OrderNotFoundError(LookupError):
    """Raised when an order ID is unknown."""


class OrderOwnershipError(PermissionError):
    """Raised when an order belongs to another authenticated user."""


class OrderDietaryRestrictionError(ValueError):
    """Raised when a cart dish conflicts with the user's current profile."""


class DeliveryAddressRequiredError(ValueError):
    """Raised when an order cannot be placed without a delivery address snapshot."""


class InvalidOrderTransitionError(ValueError):
    """Raised for arbitrary or invalid order status transitions."""


@dataclass(frozen=True)
class OrderItemSummary:
    dish_id: str
    dish_name: str
    quantity: int
    unit_price_rupees: int
    line_total_rupees: int


@dataclass(frozen=True)
class OrderSummary:
    order_id: str
    restaurant_id: str
    status: str
    items: tuple[OrderItemSummary, ...]
    total_rupees: int
    delivery_address: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class OrderPreviewSummary:
    confirmation_id: str
    cart_id: str
    restaurant_id: str
    items: tuple[OrderItemSummary, ...]
    total_rupees: int
    delivery_address: str
    expires_at: datetime
    high_value_confirmation_required: bool
    high_value_confirmed: bool
    default_budget_rupees: int | None = None
    exceeds_default_budget: bool = False


class PersistentOrderService:
    """Create and manage user-owned PostgreSQL orders transactionally."""

    TRANSITIONS: ClassVar[dict[str, str]] = {
        "PLACED": "ACCEPTED",
        "ACCEPTED": "PREPARING",
        "PREPARING": "OUT_FOR_DELIVERY",
        "OUT_FOR_DELIVERY": "DELIVERED",
    }

    def __init__(self, session: Session, ordering_service: OrderingService) -> None:
        self.session = session
        self.ordering_service = ordering_service

    def create_order(self, user_id: UUID, profile: UserProfile) -> Order:
        """Create a low-value order or reject direct high-value placement."""
        return self._create_order(
            user_id,
            profile,
            allow_high_value_confirmation=False,
        )

    def _create_order(
        self,
        user_id: UUID,
        profile: UserProfile,
        *,
        allow_high_value_confirmation: bool,
    ) -> Order:
        """Create an order after server-side eligibility and confirmation checks."""
        if profile.user_id != user_id:
            raise OrderOwnershipError("Profile does not belong to the authenticated user.")
        if not profile.address or not profile.address.strip():
            raise DeliveryAddressRequiredError(
                "A delivery address is required before placing an order."
            )

        cart = self._select_active_cart(user_id)
        if cart is None:
            checked_out = self.session.scalar(
                select(Cart.id)
                .where(Cart.user_id == user_id, Cart.status == "checked_out")
                .order_by(Cart.created_at.desc())
                .limit(1)
            )
            if checked_out is not None:
                raise CartAlreadyCheckedOutError("The checked-out cart cannot be reused.")
            raise EmptyCartError("The authenticated user has no active cart.")
        if not cart.items:
            raise EmptyCartError("Cannot place an order from an empty cart.")
        if cart.status != "active":
            raise CartAlreadyCheckedOutError("The cart is already checked out.")

        restaurant_id = cart.restaurant_id
        if not restaurant_id:
            raise EmptyCartError("The active cart has no restaurant.")
        restaurant = self.ordering_service.validate_orderable_restaurant(restaurant_id)

        snapshots: list[tuple[object, int]] = []
        total = 0
        for cart_item in sorted(cart.items, key=lambda item: item.dish_id):
            dish = self.ordering_service.get_dish(cart_item.dish_id)
            if dish.restaurant_id != restaurant.id:
                raise ValueError("All cart dishes must belong to the cart restaurant.")
            self._ensure_dish_allowed(profile, dish)
            line_total = self.ordering_service.calculate_dish_total(dish.id, cart_item.quantity)
            total += line_total
            snapshots.append((dish, cart_item.quantity))

        if total > HIGH_VALUE_ORDER_THRESHOLD_RUPEES and not allow_high_value_confirmation:
            raise HighValueConfirmationRequiredError(
                "Orders above ₹2,000 require a preview and explicit high-value confirmation."
            )

        now = datetime.now(UTC)
        order = Order(
            user_id=user_id,
            restaurant_id=restaurant.id,
            status="PLACED",
            total_rupees=total,
            delivery_address=profile.address.strip(),
            created_at=now,
            updated_at=now,
        )
        for dish, quantity in snapshots:
            order.items.append(
                OrderItem(
                    dish_id=dish.id,
                    dish_name=dish.name,
                    quantity=quantity,
                    unit_price_rupees=dish.price,
                )
            )

        with self.session.begin_nested():
            self.session.add(order)
            self.session.flush()
            cart.status = "checked_out"
            cart.updated_at = now
            self.session.flush()
        return order

    def list_orders(self, user_id: UUID) -> list[Order]:
        """Return the authenticated user's complete order history."""
        statement = (
            select(Order)
            .options(selectinload(Order.items))
            .where(Order.user_id == user_id)
            .order_by(Order.created_at.desc(), Order.id.desc())
        )
        return list(self.session.scalars(statement).all())

    def get_order(self, user_id: UUID, order_id: UUID) -> Order:
        """Retrieve an order only when it belongs to the authenticated user."""
        order = self.session.get(Order, order_id, options=(selectinload(Order.items),))
        if order is None:
            raise OrderNotFoundError("Order not found.")
        if order.user_id != user_id:
            raise OrderOwnershipError("Order does not belong to the authenticated user.")
        return order

    def advance_status(self, user_id: UUID, order_id: UUID) -> Order:
        """Internal simulator: advance only to the next valid lifecycle status."""
        order = self._locked_owned_order(user_id, order_id)
        next_status = self.TRANSITIONS.get(order.status)
        if next_status is None:
            raise InvalidOrderTransitionError(
                f"Order status {order.status} cannot be advanced by the simulator."
            )
        return self.transition_status(user_id, order_id, next_status)

    def simulate_advance(self, user_id: UUID, order_id: UUID) -> Order:
        """Explicit internal-simulator alias for lifecycle progress."""
        return self.advance_status(user_id, order_id)

    def advance_order_status(self, user_id: UUID, order_id: UUID) -> Order:
        """Compatibility name for the internal lifecycle simulator."""
        return self.advance_status(user_id, order_id)

    def transition_status(self, user_id: UUID, order_id: UUID, target_status: str) -> Order:
        """Apply an explicit target only if it is the immediate valid transition."""
        order = self._locked_owned_order(user_id, order_id)
        if self.TRANSITIONS.get(order.status) != target_status:
            raise InvalidOrderTransitionError(
                f"Invalid transition from {order.status} to {target_status}."
            )
        with self.session.begin_nested():
            order.status = target_status
            order.updated_at = datetime.now(UTC)
            self.session.flush()
        return order

    def cancel_order(self, user_id: UUID, order_id: UUID) -> Order:
        """Cancel an owned order unless it is delivered or already cancelled."""
        order = self._locked_owned_order(user_id, order_id)
        if order.status in {"DELIVERED", "CANCELLED"}:
            raise InvalidOrderTransitionError(f"Order status {order.status} cannot be cancelled.")
        with self.session.begin_nested():
            order.status = "CANCELLED"
            order.updated_at = datetime.now(UTC)
            self.session.flush()
        return order

    def summarize(self, order: Order) -> OrderSummary:
        items = tuple(
            OrderItemSummary(
                dish_id=item.dish_id,
                dish_name=item.dish_name,
                quantity=item.quantity,
                unit_price_rupees=item.unit_price_rupees,
                line_total_rupees=item.unit_price_rupees * item.quantity,
            )
            for item in sorted(order.items, key=lambda item: item.dish_id)
        )
        return OrderSummary(
            order_id=str(order.id),
            restaurant_id=order.restaurant_id,
            status=order.status,
            items=items,
            total_rupees=order.total_rupees,
            delivery_address=order.delivery_address,
            created_at=order.created_at,
            updated_at=order.updated_at,
        )

    def preview_order(
        self,
        user_id: UUID,
        profile: UserProfile,
        ttl_minutes: int = 10,
        high_value_confirmed: bool = False,
    ) -> OrderPreviewSummary:
        """Preview and optionally record explicit confirmation for a high-value cart."""
        if profile.user_id != user_id:
            raise OrderOwnershipError("Profile does not belong to the authenticated user.")
        if type(ttl_minutes) is not int or ttl_minutes < 1:
            raise ValueError("Confirmation TTL must be positive.")

        cart = self._select_active_cart(user_id)
        if cart is None or not cart.items:
            raise EmptyCartError("Cannot preview an empty or missing cart.")
        if not cart.restaurant_id:
            raise EmptyCartError("The active cart has no restaurant.")

        restaurant = self.ordering_service.validate_orderable_restaurant(cart.restaurant_id)
        items: list[OrderItemSummary] = []
        fingerprint_items: list[str] = []
        total = 0
        for cart_item in sorted(cart.items, key=lambda item: item.dish_id):
            dish = self.ordering_service.get_dish(cart_item.dish_id)
            if dish.restaurant_id != restaurant.id:
                raise ValueError("All cart dishes must belong to the cart restaurant.")
            self._ensure_dish_allowed(profile, dish)
            line_total = self.ordering_service.calculate_dish_total(dish.id, cart_item.quantity)
            total += line_total
            fingerprint_items.append(f"{dish.id}:{cart_item.quantity}")
            items.append(
                OrderItemSummary(
                    dish_id=dish.id,
                    dish_name=dish.name,
                    quantity=cart_item.quantity,
                    unit_price_rupees=dish.price,
                    line_total_rupees=line_total,
                )
            )

        high_value_confirmation_required = total > HIGH_VALUE_ORDER_THRESHOLD_RUPEES
        if type(high_value_confirmed) is not bool:
            raise ValueError("high_value_confirmed must be a boolean.")
        if high_value_confirmed and not high_value_confirmation_required:
            raise HighValueConfirmationRequiredError(
                "High-value confirmation is not required at or below ₹2,000."
            )

        fingerprint = hashlib.sha256(
            f"{restaurant.id}|{'|'.join(fingerprint_items)}".encode()
        ).hexdigest()
        now = datetime.now(UTC)
        confirmation = OrderConfirmation(
            user_id=user_id,
            cart_id=cart.id,
            restaurant_id=restaurant.id,
            cart_fingerprint=fingerprint,
            total_rupees=total,
            created_at=now,
            expires_at=now + timedelta(minutes=ttl_minutes),
            high_value_confirmed_at=(now if high_value_confirmed else None),
        )
        with self.session.begin_nested():
            self.session.add(confirmation)
            self.session.flush()

        if not profile.address or not profile.address.strip():
            raise DeliveryAddressRequiredError(
                "A delivery address is required before placing an order."
            )
        budget_limit, exceeds_budget = evaluate_budget_status(total, profile.default_budget_rupees)
        return OrderPreviewSummary(
            confirmation_id=str(confirmation.id),
            cart_id=str(cart.id),
            restaurant_id=restaurant.id,
            items=tuple(items),
            total_rupees=total,
            delivery_address=profile.address.strip(),
            expires_at=confirmation.expires_at,
            high_value_confirmation_required=high_value_confirmation_required,
            high_value_confirmed=high_value_confirmed,
            default_budget_rupees=budget_limit,
            exceeds_default_budget=exceeds_budget,
        )

    def place_confirmed_order(
        self, user_id: UUID, profile: UserProfile, confirmation_id: UUID
    ) -> Order:
        """Consume a valid preview and place the order only in the same transaction."""
        statement = (
            select(OrderConfirmation)
            .where(OrderConfirmation.id == confirmation_id)
            .with_for_update()
        )
        confirmation = self.session.execute(statement).scalar_one_or_none()
        if confirmation is None:
            raise ConfirmationNotFoundError("Order confirmation not found.")
        if confirmation.user_id != user_id:
            raise ConfirmationOwnershipError(
                "Order confirmation does not belong to the authenticated user."
            )
        if confirmation.used_at is not None:
            raise ConfirmationUsedError("Order confirmation has already been used.")
        if confirmation.expires_at <= datetime.now(UTC):
            raise ConfirmationExpiredError("Order confirmation has expired.")
        if (
            confirmation.total_rupees > HIGH_VALUE_ORDER_THRESHOLD_RUPEES
            and confirmation.high_value_confirmed_at is None
        ):
            raise HighValueConfirmationRequiredError(
                "Orders above ₹2,000 require explicit high-value confirmation."
            )

        cart = self._select_active_cart(user_id)
        if cart is None or cart.id != confirmation.cart_id:
            raise ConfirmationCartChangedError("The active cart changed after preview.")
        if cart.restaurant_id != confirmation.restaurant_id:
            raise ConfirmationCartChangedError("The cart restaurant changed after preview.")

        restaurant = self.ordering_service.validate_orderable_restaurant(cart.restaurant_id)
        fingerprint_items: list[str] = []
        current_total = 0
        for cart_item in sorted(cart.items, key=lambda item: item.dish_id):
            dish = self.ordering_service.get_dish(cart_item.dish_id)
            if dish.restaurant_id != restaurant.id:
                raise ValueError("All cart dishes must belong to the cart restaurant.")
            self._ensure_dish_allowed(profile, dish)
            current_total += self.ordering_service.calculate_dish_total(dish.id, cart_item.quantity)
            fingerprint_items.append(f"{dish.id}:{cart_item.quantity}")

        current_fingerprint = hashlib.sha256(
            f"{restaurant.id}|{'|'.join(fingerprint_items)}".encode()
        ).hexdigest()
        if current_fingerprint != confirmation.cart_fingerprint:
            raise ConfirmationCartChangedError("The cart changed after preview.")
        if current_total != confirmation.total_rupees:
            raise ConfirmationCartChangedError("The preview total no longer matches the cart.")

        order = self._create_order(
            user_id,
            profile,
            allow_high_value_confirmation=True,
        )
        with self.session.begin_nested():
            confirmation.used_at = datetime.now(UTC)
            self.session.flush()
        return order

    def _select_active_cart(self, user_id: UUID) -> Cart | None:
        statement = (
            select(Cart)
            .options(selectinload(Cart.items))
            .where(Cart.user_id == user_id, Cart.status == "active")
            .with_for_update()
        )
        return self.session.execute(statement).scalar_one_or_none()

    def _locked_owned_order(self, user_id: UUID, order_id: UUID) -> Order:
        statement = (
            select(Order)
            .options(selectinload(Order.items))
            .where(Order.id == order_id)
            .with_for_update()
        )
        order = self.session.execute(statement).scalar_one_or_none()
        if order is None:
            raise OrderNotFoundError("Order not found.")
        if order.user_id != user_id:
            raise OrderOwnershipError("Order does not belong to the authenticated user.")
        return order

    @staticmethod
    def _ensure_profile_owner(profile: UserProfile, user_id: UUID) -> None:
        if profile.user_id != user_id:
            raise OrderOwnershipError("Profile does not belong to the authenticated user.")

    def _ensure_dish_allowed(self, profile: UserProfile, dish: object) -> None:
        self._ensure_profile_owner(profile, profile.user_id)
        try:
            diet, jain_only = resolve_profile_policy(profile.diet)
            allergens = validate_profile_allergens(profile.allergens)
        except ValueError as exc:
            raise OrderDietaryRestrictionError(str(exc)) from exc
        if not filter_dishes([dish], diet=diet, excluded_allergens=allergens, jain_only=jain_only):
            raise OrderDietaryRestrictionError(
                "A cart dish violates the account's dietary restrictions."
            )


class ConfirmationNotFoundError(LookupError):
    """Raised when a confirmation ID is unknown or unavailable."""


class ConfirmationOwnershipError(PermissionError):
    """Raised when a confirmation belongs to another authenticated user."""


class ConfirmationExpiredError(ValueError):
    """Raised when a preview confirmation has expired."""


class ConfirmationUsedError(ValueError):
    """Raised when a preview confirmation has already been consumed."""


class ConfirmationCartChangedError(ValueError):
    """Raised when the active cart changed after preview."""


class HighValueConfirmationRequiredError(ValueError):
    """Raised when an order above ₹2,000 lacks explicit server-bound confirmation."""
