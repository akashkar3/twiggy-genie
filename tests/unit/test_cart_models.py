"""Unit tests for cart domain models."""

import pytest
from pydantic import ValidationError

from twiggy_genie.domain.cart import Cart, CartItem


def test_cart_item_accepts_positive_integer_quantity() -> None:
    item = CartItem(dish_id="D0001", quantity=2)

    assert item.dish_id == "D0001"
    assert item.quantity == 2


@pytest.mark.parametrize("quantity", [0, -1, True, False, 1.5, "2"])
def test_cart_item_rejects_invalid_quantity(quantity: object) -> None:
    with pytest.raises(ValidationError):
        CartItem.model_validate({"dish_id": "D0001", "quantity": quantity})


def test_cart_defaults_to_no_restaurant_and_no_items() -> None:
    cart = Cart(cart_id="C001")

    assert cart.restaurant_id is None
    assert cart.items == []


def test_cart_accepts_restaurant_and_cart_items() -> None:
    cart = Cart(
        cart_id="C001",
        restaurant_id="R001",
        items=[CartItem(dish_id="D0001", quantity=2)],
    )

    assert cart.restaurant_id == "R001"
    assert cart.items == [CartItem(dish_id="D0001", quantity=2)]
