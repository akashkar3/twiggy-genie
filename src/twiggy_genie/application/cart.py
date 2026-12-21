"""In-memory cart workflows backed by the ordering service."""

from __future__ import annotations

from copy import deepcopy
from uuid import uuid4

from twiggy_genie.application.ordering import OrderingService
from twiggy_genie.domain.cart import Cart, CartItem


class CartNotFoundError(LookupError):
    """Raised when a requested cart ID is not present in this service."""


class CartItemNotFoundError(LookupError):
    """Raised when a requested dish is not present in a cart."""


class CartRestaurantMismatchError(ValueError):
    """Raised when a cart already belongs to a different restaurant."""


class CartService:
    """Manage in-memory carts while delegating catalog rules and prices."""

    def __init__(self, ordering_service: OrderingService) -> None:
        self.ordering_service = ordering_service
        self._carts: dict[str, Cart] = {}

    def create_cart(self) -> Cart:
        """Create a uniquely identified empty cart and return a detached copy."""
        cart = Cart(cart_id=str(uuid4()))
        self._carts[cart.cart_id] = cart
        return deepcopy(cart)

    def get_cart(self, cart_id: str) -> Cart:
        """Return a detached copy of a known cart."""
        return deepcopy(self._get_internal_cart(cart_id))

    def add_item(self, cart_id: str, dish_id: str, quantity: int = 1) -> Cart:
        """Add quantity for an open restaurant's dish to a single-restaurant cart."""
        normalized_dish_id = self._normalize_dish_id(dish_id)
        cart = self._get_internal_cart(cart_id)
        new_item = CartItem(dish_id=normalized_dish_id, quantity=quantity)
        dish = self.ordering_service.get_dish(new_item.dish_id)
        self.ordering_service.validate_orderable_restaurant(dish.restaurant_id)

        if cart.restaurant_id is not None and cart.restaurant_id != dish.restaurant_id:
            raise CartRestaurantMismatchError(
                f"Cart {cart_id} belongs to restaurant {cart.restaurant_id}; "
                f"cannot add a dish from restaurant {dish.restaurant_id}"
            )

        for item in cart.items:
            if item.dish_id == new_item.dish_id:
                combined_item = CartItem(
                    dish_id=item.dish_id,
                    quantity=item.quantity + new_item.quantity,
                )
                item.quantity = combined_item.quantity
                return deepcopy(cart)

        cart.restaurant_id = dish.restaurant_id
        cart.items.append(new_item)
        return deepcopy(cart)

    def update_item(self, cart_id: str, dish_id: str, quantity: int) -> Cart:
        """Replace the quantity of an existing cart item."""
        normalized_dish_id = self._normalize_dish_id(dish_id)
        cart = self._get_internal_cart(cart_id)
        item = self._find_item(cart, normalized_dish_id)
        validated_item = CartItem(dish_id=normalized_dish_id, quantity=quantity)
        item.quantity = validated_item.quantity
        return deepcopy(cart)

    def remove_item(self, cart_id: str, dish_id: str) -> Cart:
        """Remove an item and clear the restaurant association when the cart empties."""
        normalized_dish_id = self._normalize_dish_id(dish_id)
        cart = self._get_internal_cart(cart_id)
        item = self._find_item(cart, normalized_dish_id)
        cart.items.remove(item)
        if not cart.items:
            cart.restaurant_id = None
        return deepcopy(cart)

    def clear_cart(self, cart_id: str) -> Cart:
        """Remove every item from a known cart and reset its restaurant."""
        cart = self._get_internal_cart(cart_id)
        cart.items.clear()
        cart.restaurant_id = None
        return deepcopy(cart)

    def calculate_cart_total(self, cart_id: str) -> int:
        """Calculate a cart subtotal from current dataset prices."""
        cart = self._get_internal_cart(cart_id)
        return sum(
            self.ordering_service.calculate_dish_total(item.dish_id, item.quantity)
            for item in cart.items
        )

    def _get_internal_cart(self, cart_id: str) -> Cart:
        """Return internal cart state after validating the cart ID."""
        if not isinstance(cart_id, str) or not cart_id.strip():
            raise ValueError("cart_id must be a non-empty string")
        try:
            return self._carts[cart_id]
        except KeyError as exc:
            raise CartNotFoundError(f"Cart not found: {cart_id}") from exc

    @staticmethod
    def _normalize_dish_id(dish_id: str) -> str:
        """Strip a dish ID and reject empty or non-string values."""
        if not isinstance(dish_id, str) or not dish_id.strip():
            raise ValueError("dish_id must be a non-empty string")
        return dish_id.strip()

    @staticmethod
    def _find_item(cart: Cart, dish_id: str) -> CartItem:
        """Return a cart item by dish ID or raise a clear not-found error."""
        for item in cart.items:
            if item.dish_id == dish_id:
                return item
        raise CartItemNotFoundError(f"Dish {dish_id} is not in cart {cart.cart_id}")
