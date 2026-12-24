"""MCP registration and serialization for in-memory cart tools."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError

from twiggy_genie.application.cart import (
    CartItemNotFoundError,
    CartNotFoundError,
    CartRestaurantMismatchError,
    CartService,
)
from twiggy_genie.application.ordering import CatalogItemNotFoundError
from twiggy_genie.data.repository import DatasetLoadError
from twiggy_genie.domain.cart import Cart, CartItem
from twiggy_genie.domain.policies import RestaurantClosedError


def _cart_item_payload(item: CartItem) -> dict[str, object]:
    """Serialize an item without adding derived or user-provided price data."""
    return {"dish_id": item.dish_id, "quantity": item.quantity}


def _cart_payload(cart: Cart) -> dict[str, object]:
    """Serialize a cart and its items into JSON-compatible data."""
    return {
        "cart_id": cart.cart_id,
        "restaurant_id": cart.restaurant_id,
        "items": [_cart_item_payload(item) for item in cart.items],
    }


def _error(code: str, message: str) -> dict[str, object]:
    """Build the expected-error response shape used by catalog tools."""
    return {"ok": False, "error": {"code": code, "message": message}}


def register_cart_tools(server: FastMCP, cart_service: CartService) -> None:
    """Register the cart management tools on an MCP server instance."""

    @server.tool()
    def create_cart() -> dict[str, Any]:
        """Create a new empty cart and return its generated cart ID."""
        cart = cart_service.create_cart()
        return {"ok": True, "cart": _cart_payload(cart)}

    @server.tool()
    def get_cart(cart_id: str) -> dict[str, Any]:
        """Get the current items and restaurant association for a cart ID."""
        try:
            cart = cart_service.get_cart(cart_id)
        except CartNotFoundError as exc:
            return _error("cart_not_found", str(exc))
        except ValueError as exc:
            return _error("invalid_argument", str(exc))
        return {"ok": True, "cart": _cart_payload(cart)}

    @server.tool()
    def calculate_cart_total(cart_id: str) -> dict[str, Any]:
        """Calculate a cart subtotal using authoritative dataset dish prices."""
        try:
            subtotal = cart_service.calculate_cart_total(cart_id)
        except CartNotFoundError as exc:
            return _error("cart_not_found", str(exc))
        except CatalogItemNotFoundError as exc:
            return _error("unknown_dish", str(exc))
        except DatasetLoadError as exc:
            return _error("dataset_error", str(exc))
        except ValueError as exc:
            return _error("invalid_argument", str(exc))
        return {
            "ok": True,
            "cart_id": cart_id,
            "subtotal_rupees": subtotal,
            "currency": "INR",
        }

    @server.tool()
    def add_to_cart(cart_id: str, dish_id: str, quantity: int = 1) -> dict[str, Any]:
        """Add a dataset dish to a cart; quantity must be a positive integer.

        Dish prices are read from the dataset by the application service and
        are not accepted as tool arguments.
        """
        try:
            cart = cart_service.add_item(cart_id, dish_id, quantity)
        except CartNotFoundError as exc:
            return _error("cart_not_found", str(exc))
        except CatalogItemNotFoundError as exc:
            return _error("unknown_dish", str(exc))
        except RestaurantClosedError as exc:
            return _error("restaurant_closed", str(exc))
        except CartRestaurantMismatchError as exc:
            return _error("restaurant_mismatch", str(exc))
        except DatasetLoadError as exc:
            return _error("dataset_error", str(exc))
        except ValidationError as exc:
            return _error("invalid_argument", str(exc))
        except ValueError as exc:
            return _error("invalid_argument", str(exc))
        return {"ok": True, "cart": _cart_payload(cart)}

    @server.tool()
    def update_cart_item(cart_id: str, dish_id: str, quantity: int) -> dict[str, Any]:
        """Replace the quantity of an existing item in a cart."""
        try:
            cart = cart_service.update_item(cart_id, dish_id, quantity)
        except CartNotFoundError as exc:
            return _error("cart_not_found", str(exc))
        except CartItemNotFoundError as exc:
            return _error("cart_item_not_found", str(exc))
        except ValidationError as exc:
            return _error("invalid_argument", str(exc))
        except ValueError as exc:
            return _error("invalid_argument", str(exc))
        return {"ok": True, "cart": _cart_payload(cart)}

    @server.tool()
    def remove_from_cart(cart_id: str, dish_id: str) -> dict[str, Any]:
        """Remove one dish from a cart."""
        try:
            cart = cart_service.remove_item(cart_id, dish_id)
        except CartNotFoundError as exc:
            return _error("cart_not_found", str(exc))
        except CartItemNotFoundError as exc:
            return _error("cart_item_not_found", str(exc))
        except ValueError as exc:
            return _error("invalid_argument", str(exc))
        return {"ok": True, "cart": _cart_payload(cart)}

    @server.tool()
    def clear_cart(cart_id: str) -> dict[str, Any]:
        """Remove all items from a cart and clear its restaurant association."""
        try:
            cart = cart_service.clear_cart(cart_id)
        except CartNotFoundError as exc:
            return _error("cart_not_found", str(exc))
        except ValueError as exc:
            return _error("invalid_argument", str(exc))
        return {"ok": True, "cart": _cart_payload(cart)}
