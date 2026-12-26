"""Authenticated PostgreSQL cart workflows backed by the trusted catalog."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from twiggy_genie.application.ordering import OrderingService
from twiggy_genie.db.commerce_models import Cart, CartItem
from twiggy_genie.db.models import UserProfile
from twiggy_genie.domain.cart import CartItem as CartItemInput
from twiggy_genie.domain.models import Dish
from twiggy_genie.domain.policies import (
    evaluate_budget_status,
    filter_dishes,
    resolve_profile_policy,
    validate_profile_allergens,
)


class ActiveCartNotFoundError(LookupError):
    """Raised when the authenticated user has no active cart."""


class PersistentCartItemNotFoundError(LookupError):
    """Raised when a dish is not present in the authenticated user's active cart."""


class CartRestaurantConflictError(ValueError):
    """Raised when an item belongs to a different restaurant than the active cart."""


class CartDietaryRestrictionError(ValueError):
    """Raised when a dish violates the authenticated user's profile restrictions."""


@dataclass(frozen=True)
class CartLineSummary:
    """A cart line enriched from the authoritative dataset at response time."""

    dish_id: str
    dish_name: str
    quantity: int
    unit_price_rupees: int
    line_total_rupees: int


@dataclass(frozen=True)
class CartSummary:
    """Safe cart representation with dataset-derived prices and subtotal."""

    cart_id: str
    restaurant_id: str | None
    status: str
    items: tuple[CartLineSummary, ...]
    subtotal_rupees: int
    default_budget_rupees: int | None = None
    exceeds_default_budget: bool = False


class PersistentCartService:
    """Manage one active, user-owned cart in the current database transaction.

    The caller owns commit and rollback. Cart rows are locked during edits;
    the PostgreSQL partial unique index remains the final guard against two
    concurrent first-cart requests for one user.
    """

    def __init__(self, session: Session, ordering_service: OrderingService) -> None:
        self.session = session
        self.ordering_service = ordering_service

    def get_active_cart(self, user_id: UUID, *, create: bool = False) -> Cart:
        """Return the user's active cart, optionally creating it atomically."""
        cart = self._select_active_cart(user_id, lock=True)
        if cart is not None:
            return cart
        if not create:
            raise ActiveCartNotFoundError("Active cart not found.")

        new_cart = Cart(user_id=user_id, status="active")
        try:
            with self.session.begin_nested():
                self.session.add(new_cart)
                self.session.flush()
        except IntegrityError:
            # A concurrent request may have won the partial unique-index race.
            cart = self._select_active_cart(user_id, lock=True)
            if cart is None:
                raise
            return cart
        return new_cart

    def add_item(
        self,
        user_id: UUID,
        profile: UserProfile,
        dish_id: str,
        quantity: int = 1,
    ) -> Cart:
        """Add a profile-eligible dish from an open restaurant to the cart."""
        validated = self._validated_item(dish_id, quantity)
        cart = self.get_active_cart(user_id, create=True)
        dish = self.ordering_service.get_dish(validated.dish_id)
        self._ensure_dish_allowed(profile, user_id, dish)
        self.ordering_service.validate_orderable_restaurant(dish.restaurant_id)

        if cart.restaurant_id is not None and cart.restaurant_id != dish.restaurant_id:
            raise CartRestaurantConflictError(
                "An active cart can contain dishes from one restaurant."
            )
        self._ensure_existing_items_allowed(cart, profile, user_id)

        existing = next((item for item in cart.items if item.dish_id == validated.dish_id), None)
        if existing is not None:
            combined = self._validated_item(
                existing.dish_id, existing.quantity + validated.quantity
            )
            existing.quantity = combined.quantity
        else:
            cart.restaurant_id = dish.restaurant_id
            cart.items.append(CartItem(dish_id=validated.dish_id, quantity=validated.quantity))
        self._touch(cart)
        self.session.flush()
        return cart

    def update_item(self, user_id: UUID, profile: UserProfile, dish_id: str, quantity: int) -> Cart:
        """Replace an existing line quantity after rechecking eligibility and openness."""
        validated = self._validated_item(dish_id, quantity)
        cart = self.get_active_cart(user_id)
        item = self._find_item(cart, validated.dish_id)
        dish = self.ordering_service.get_dish(validated.dish_id)
        self._ensure_dish_allowed(profile, user_id, dish)
        self.ordering_service.validate_orderable_restaurant(dish.restaurant_id)
        if cart.restaurant_id != dish.restaurant_id:
            raise CartRestaurantConflictError("The cart restaurant does not match this dish.")
        self._ensure_existing_items_allowed(cart, profile, user_id)
        item.quantity = validated.quantity
        self._touch(cart)
        self.session.flush()
        return cart

    def remove_item(self, user_id: UUID, dish_id: str) -> Cart:
        """Remove an item; removal remains available if a restaurant has closed."""
        normalized_id = self._normalize_dish_id(dish_id)
        cart = self.get_active_cart(user_id)
        item = self._find_item(cart, normalized_id)
        cart.items.remove(item)
        if not cart.items:
            cart.restaurant_id = None
        self._touch(cart)
        self.session.flush()
        return cart

    def clear_cart(self, user_id: UUID) -> Cart:
        """Clear all items and reset the restaurant association."""
        cart = self.get_active_cart(user_id)
        cart.items.clear()
        cart.restaurant_id = None
        self._touch(cart)
        self.session.flush()
        return cart

    def summarize(self, cart: Cart, *, profile: UserProfile | None = None) -> CartSummary:
        """Calculate line totals only from current dataset prices and names."""
        lines: list[CartLineSummary] = []
        for item in sorted(cart.items, key=lambda current: current.dish_id):
            dish = self.ordering_service.get_dish(item.dish_id)
            if cart.restaurant_id != dish.restaurant_id:
                raise CartRestaurantConflictError(
                    "The cart contains a dish from another restaurant."
                )
            line_total = self.ordering_service.calculate_dish_total(item.dish_id, item.quantity)
            lines.append(
                CartLineSummary(
                    dish_id=dish.id,
                    dish_name=dish.name,
                    quantity=item.quantity,
                    unit_price_rupees=dish.price,
                    line_total_rupees=line_total,
                )
            )
        subtotal = sum(line.line_total_rupees for line in lines)
        budget_limit: int | None = None
        exceeds_budget = False
        if profile is not None:
            self._ensure_profile_owner(profile, cart.user_id)
            budget_limit, exceeds_budget = evaluate_budget_status(
                subtotal, profile.default_budget_rupees
            )
        return CartSummary(
            cart_id=str(cart.id),
            restaurant_id=cart.restaurant_id,
            status=cart.status,
            items=tuple(lines),
            subtotal_rupees=subtotal,
            default_budget_rupees=budget_limit,
            exceeds_default_budget=exceeds_budget,
        )

    def _select_active_cart(self, user_id: UUID, *, lock: bool) -> Cart | None:
        statement = (
            select(Cart)
            .options(selectinload(Cart.items))
            .where(Cart.user_id == user_id, Cart.status == "active")
        )
        if lock:
            statement = statement.with_for_update()
        return self.session.execute(statement).scalar_one_or_none()

    @staticmethod
    def _validated_item(dish_id: str, quantity: int) -> CartItemInput:
        normalized_id = PersistentCartService._normalize_dish_id(dish_id)
        return CartItemInput.model_validate({"dish_id": normalized_id, "quantity": quantity})

    @staticmethod
    def _normalize_dish_id(dish_id: str) -> str:
        if not isinstance(dish_id, str) or not dish_id.strip():
            raise ValueError("dish_id must be a non-empty string")
        return dish_id.strip()

    def _find_item(self, cart: Cart, dish_id: str) -> CartItem:
        item = next((current for current in cart.items if current.dish_id == dish_id), None)
        if item is None:
            raise PersistentCartItemNotFoundError("Cart item not found.")
        return item

    @staticmethod
    def _ensure_profile_owner(profile: UserProfile, user_id: UUID) -> None:
        if profile.user_id != user_id:
            raise PermissionError("Profile does not belong to the authenticated user.")

    def _ensure_dish_allowed(self, profile: UserProfile, user_id: UUID, dish: Dish) -> None:
        self._ensure_profile_owner(profile, user_id)
        try:
            diet, jain_only = resolve_profile_policy(profile.diet)
            allergens = validate_profile_allergens(profile.allergens)
        except ValueError as exc:
            raise CartDietaryRestrictionError(str(exc)) from exc
        if not filter_dishes(
            [dish],
            diet=diet,
            excluded_allergens=allergens,
            jain_only=jain_only,
        ):
            raise CartDietaryRestrictionError("Dish violates the account's dietary restrictions.")

    def _ensure_existing_items_allowed(
        self, cart: Cart, profile: UserProfile, user_id: UUID
    ) -> None:
        for item in cart.items:
            dish = self.ordering_service.get_dish(item.dish_id)
            if dish.restaurant_id != cart.restaurant_id:
                raise CartRestaurantConflictError(
                    "The cart contains a dish from another restaurant."
                )
            self._ensure_dish_allowed(profile, user_id, dish)

    @staticmethod
    def _touch(cart: Cart) -> None:
        cart.updated_at = datetime.now(UTC)
