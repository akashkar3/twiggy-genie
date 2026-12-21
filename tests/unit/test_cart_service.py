"""Unit tests for the in-memory cart service."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import twiggy_genie.application.cart as cart_module
from twiggy_genie.application.cart import (
    CartItemNotFoundError,
    CartNotFoundError,
    CartRestaurantMismatchError,
    CartService,
)
from twiggy_genie.application.ordering import CatalogItemNotFoundError, OrderingService
from twiggy_genie.data.repository import DatasetRepository
from twiggy_genie.domain.cart import CartItem
from twiggy_genie.domain.policies import RestaurantClosedError


def write_json(path: Path, value: object) -> None:
    """Write a small temporary dataset file."""
    path.write_text(json.dumps(value), encoding="utf-8")


def restaurant_record(restaurant_id: str, *, is_open: bool) -> dict[str, object]:
    return {
        "id": restaurant_id,
        "name": f"Kitchen {restaurant_id}",
        "city": "Bengaluru",
        "cuisine": "South Indian",
        "description": "Test restaurant.",
        "lat": 13.0,
        "lng": 77.0,
        "rating": 4.0,
        "open_hours": "10:00-23:00",
        "is_open": is_open,
        "price_band": 2,
    }


def dish_record(dish_id: str, restaurant_id: str, price: int) -> dict[str, object]:
    return {
        "id": dish_id,
        "restaurant_id": restaurant_id,
        "name": f"Dish {dish_id}",
        "veg_type": "veg",
        "jain_friendly": True,
        "spice_level": 2,
        "allergens": [],
        "price": price,
        "prep_minutes": 10,
        "rating": 4.0,
    }


@pytest.fixture
def cart_service(tmp_path: Path) -> CartService:
    """Build a cart service over an isolated validated dataset."""
    write_json(
        tmp_path / "restaurants.json",
        [
            restaurant_record("R001", is_open=True),
            restaurant_record("R002", is_open=True),
            restaurant_record("R003", is_open=False),
        ],
    )
    write_json(
        tmp_path / "dishes.json",
        [
            dish_record("D0001", "R001", 120),
            dish_record("D0002", "R001", 250),
            dish_record("D0003", "R002", 300),
            dish_record("D0004", "R003", 400),
        ],
    )
    ordering_service = OrderingService(DatasetRepository(tmp_path))
    return CartService(ordering_service)


def test_create_cart_generates_unique_ids_and_empty_state(cart_service: CartService) -> None:
    first = cart_service.create_cart()
    second = cart_service.create_cart()

    assert first.cart_id != second.cart_id
    assert first.restaurant_id is None
    assert first.items == []
    assert second.restaurant_id is None
    assert second.items == []


def test_carts_are_independent(cart_service: CartService) -> None:
    first = cart_service.create_cart()
    second = cart_service.create_cart()

    cart_service.add_item(first.cart_id, "D0001")

    assert [item.dish_id for item in cart_service.get_cart(first.cart_id).items] == ["D0001"]
    assert cart_service.get_cart(second.cart_id).items == []


def test_unknown_cart_id_raises_clear_error(cart_service: CartService) -> None:
    with pytest.raises(CartNotFoundError, match="Cart not found: missing"):
        cart_service.get_cart("missing")


def test_add_item_sets_restaurant_and_quantity(cart_service: CartService) -> None:
    cart = cart_service.create_cart()

    updated = cart_service.add_item(cart.cart_id, "D0001", quantity=2)

    assert updated.restaurant_id == "R001"
    assert [(item.dish_id, item.quantity) for item in updated.items] == [("D0001", 2)]


@pytest.mark.parametrize("dish_id", ["", "   "])
def test_add_item_rejects_empty_dish_id(cart_service: CartService, dish_id: str) -> None:
    cart = cart_service.create_cart()

    with pytest.raises(ValueError, match="dish_id must be a non-empty string"):
        cart_service.add_item(cart.cart_id, dish_id)


def test_add_item_strips_dish_id(cart_service: CartService) -> None:
    cart = cart_service.create_cart()

    updated = cart_service.add_item(cart.cart_id, "  D0001  ")

    assert [(item.dish_id, item.quantity) for item in updated.items] == [("D0001", 1)]


def test_adding_same_dish_increases_quantity(cart_service: CartService) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001", quantity=2)

    updated = cart_service.add_item(cart.cart_id, "D0001", quantity=3)

    assert [(item.dish_id, item.quantity) for item in updated.items] == [("D0001", 5)]


def test_combined_quantity_is_validated_before_stored_item_changes(
    cart_service: CartService, monkeypatch: pytest.MonkeyPatch
) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001", quantity=2)
    original_cart_item = cart_module.CartItem

    def reject_combined_quantity(*, dish_id: str, quantity: int) -> CartItem:
        if quantity == 5:
            raise ValueError("combined quantity rejected")
        return original_cart_item(dish_id=dish_id, quantity=quantity)

    monkeypatch.setattr(cart_module, "CartItem", reject_combined_quantity)

    with pytest.raises(ValueError, match="combined quantity rejected"):
        cart_service.add_item(cart.cart_id, "D0001", quantity=3)

    stored_items = cart_service.get_cart(cart.cart_id).items
    assert [(item.dish_id, item.quantity) for item in stored_items] == [("D0001", 2)]


def test_failed_addition_leaves_cart_unchanged(cart_service: CartService) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001", quantity=2)
    before = cart_service.get_cart(cart.cart_id)

    with pytest.raises(ValidationError):
        cart_service.add_item(cart.cart_id, "D0001", quantity=0)

    assert cart_service.get_cart(cart.cart_id) == before


@pytest.mark.parametrize("quantity", [True, False, 1.5, "2", 0, -1])
def test_add_item_rejects_invalid_quantity(cart_service: CartService, quantity: object) -> None:
    cart = cart_service.create_cart()

    with pytest.raises(ValidationError):
        cart_service.add_item(cart.cart_id, "D0001", quantity)  # type: ignore[arg-type]


def test_add_unknown_dish_raises_catalog_error(cart_service: CartService) -> None:
    cart = cart_service.create_cart()

    with pytest.raises(CatalogItemNotFoundError, match="Dish not found: D9999"):
        cart_service.add_item(cart.cart_id, "D9999")


def test_add_dish_from_closed_restaurant_is_rejected(cart_service: CartService) -> None:
    cart = cart_service.create_cart()

    with pytest.raises(RestaurantClosedError, match="R003 is closed"):
        cart_service.add_item(cart.cart_id, "D0004")


def test_add_dish_from_different_restaurant_is_rejected(cart_service: CartService) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001")

    with pytest.raises(CartRestaurantMismatchError, match="belongs to restaurant R001"):
        cart_service.add_item(cart.cart_id, "D0003")


def test_update_item_replaces_quantity(cart_service: CartService) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001", quantity=2)

    updated = cart_service.update_item(cart.cart_id, "D0001", quantity=4)

    assert [(item.dish_id, item.quantity) for item in updated.items] == [("D0001", 4)]


@pytest.mark.parametrize("dish_id", ["", "   "])
def test_update_item_rejects_empty_dish_id(cart_service: CartService, dish_id: str) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001")

    with pytest.raises(ValueError, match="dish_id must be a non-empty string"):
        cart_service.update_item(cart.cart_id, dish_id, quantity=2)


def test_update_item_strips_dish_id(cart_service: CartService) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001")

    updated = cart_service.update_item(cart.cart_id, " D0001 ", quantity=3)

    assert [(item.dish_id, item.quantity) for item in updated.items] == [("D0001", 3)]


@pytest.mark.parametrize("quantity", [True, 1.5, "3", 0, -2])
def test_update_item_rejects_invalid_quantity(cart_service: CartService, quantity: object) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001")

    with pytest.raises(ValidationError):
        cart_service.update_item(cart.cart_id, "D0001", quantity)  # type: ignore[arg-type]


def test_update_nonexistent_item_raises_clear_error(cart_service: CartService) -> None:
    cart = cart_service.create_cart()

    with pytest.raises(CartItemNotFoundError, match="D0001 is not in cart"):
        cart_service.update_item(cart.cart_id, "D0001", quantity=2)


def test_remove_item_preserves_other_items(cart_service: CartService) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001")
    cart_service.add_item(cart.cart_id, "D0002")

    updated = cart_service.remove_item(cart.cart_id, "D0001")

    assert updated.restaurant_id == "R001"
    assert [(item.dish_id, item.quantity) for item in updated.items] == [("D0002", 1)]


@pytest.mark.parametrize("dish_id", ["", "   "])
def test_remove_item_rejects_empty_dish_id(cart_service: CartService, dish_id: str) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001")

    with pytest.raises(ValueError, match="dish_id must be a non-empty string"):
        cart_service.remove_item(cart.cart_id, dish_id)


def test_remove_item_strips_dish_id(cart_service: CartService) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001")

    updated = cart_service.remove_item(cart.cart_id, " D0001 ")

    assert updated.items == []
    assert updated.restaurant_id is None


def test_removing_final_item_resets_restaurant_id(cart_service: CartService) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001")

    updated = cart_service.remove_item(cart.cart_id, "D0001")

    assert updated.items == []
    assert updated.restaurant_id is None


def test_remove_nonexistent_item_raises_clear_error(cart_service: CartService) -> None:
    cart = cart_service.create_cart()

    with pytest.raises(CartItemNotFoundError, match="D0001 is not in cart"):
        cart_service.remove_item(cart.cart_id, "D0001")


def test_clear_cart_removes_items_and_resets_restaurant(cart_service: CartService) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001")
    cart_service.add_item(cart.cart_id, "D0002")

    cleared = cart_service.clear_cart(cart.cart_id)

    assert cleared.items == []
    assert cleared.restaurant_id is None


def test_calculate_cart_total_uses_ordering_service_dataset_prices(
    cart_service: CartService,
) -> None:
    cart = cart_service.create_cart()
    cart_service.add_item(cart.cart_id, "D0001", quantity=2)
    cart_service.add_item(cart.cart_id, "D0002", quantity=3)

    assert cart_service.calculate_cart_total(cart.cart_id) == (120 * 2) + (250 * 3)


def test_returned_cart_copies_cannot_mutate_internal_state(cart_service: CartService) -> None:
    created = cart_service.create_cart()
    created.items.append(CartItem(dish_id="D0001", quantity=9))
    created.restaurant_id = "R999"

    internal_copy = cart_service.get_cart(created.cart_id)
    assert internal_copy.items == []
    assert internal_copy.restaurant_id is None

    cart_service.add_item(created.cart_id, "D0001")
    fetched = cart_service.get_cart(created.cart_id)
    fetched.items[0].quantity = 99
    fetched.items.clear()
    fetched.restaurant_id = "R999"

    final_copy = cart_service.get_cart(created.cart_id)
    assert final_copy.restaurant_id == "R001"
    assert [(item.dish_id, item.quantity) for item in final_copy.items] == [("D0001", 1)]
