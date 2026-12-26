"""Unit coverage for strict order schemas and lifecycle transition rules."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from twiggy_genie.application.order_management import (
    InvalidOrderTransitionError,
    PersistentOrderService,
    requires_high_value_confirmation,
)
from twiggy_genie.schemas.order import OrderCreate, OrderResponse


def test_order_create_rejects_client_supplied_trusted_fields() -> None:
    for payload in (
        {"user_id": str(uuid4())},
        {"total_rupees": 1},
        {"status": "DELIVERED"},
        {"restaurant_id": "R001"},
        {"unit_price_rupees": 1},
    ):
        with pytest.raises(ValidationError):
            OrderCreate.model_validate(payload)


def test_order_create_accepts_only_empty_object() -> None:
    assert OrderCreate.model_validate({}).model_dump() == {}


def test_order_response_is_strict() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError):
        OrderResponse.model_validate(
            {
                "order_id": str(uuid4()),
                "restaurant_id": "R001",
                "status": "PLACED",
                "items": [],
                "total_rupees": 0,
                "delivery_address": "10 Test Street",
                "created_at": now,
                "updated_at": now,
                "unexpected": True,
            }
        )


def test_lifecycle_transition_map_is_linear() -> None:
    assert PersistentOrderService.TRANSITIONS == {
        "PLACED": "ACCEPTED",
        "ACCEPTED": "PREPARING",
        "PREPARING": "OUT_FOR_DELIVERY",
        "OUT_FOR_DELIVERY": "DELIVERED",
    }


def test_invalid_transition_error_is_application_error() -> None:
    error = InvalidOrderTransitionError("Invalid transition from PLACED to DELIVERED.")
    assert "PLACED" in str(error)


def test_high_value_confirmation_threshold_is_strictly_above_2000() -> None:
    assert requires_high_value_confirmation(2000) is False
    assert requires_high_value_confirmation(2001) is True


@pytest.mark.parametrize("total", [-1, True, 1.5, "2000"])
def test_high_value_confirmation_rejects_malformed_total(total: object) -> None:
    with pytest.raises(ValueError):
        requires_high_value_confirmation(total)  # type: ignore[arg-type]


def test_preview_response_soft_budget_is_independent_of_high_value_confirmation() -> None:
    from twiggy_genie.schemas.order import OrderPreviewResponse

    now = datetime.now(UTC)
    payload = OrderPreviewResponse.model_validate(
        {
            "confirmation_id": str(uuid4()),
            "cart_id": str(uuid4()),
            "restaurant_id": "R001",
            "items": [],
            "total_rupees": 2500,
            "delivery_address": "10 Test Street",
            "expires_at": now,
            "high_value_confirmation_required": True,
            "high_value_confirmed": False,
            "default_budget_rupees": 5000,
            "exceeds_default_budget": False,
        }
    )
    assert payload.default_budget_rupees == 5000
    assert payload.exceeds_default_budget is False
    assert payload.high_value_confirmation_required is True
    assert requires_high_value_confirmation(payload.total_rupees) is True


def test_persistent_cart_summarize_computes_soft_budget_status() -> None:
    from twiggy_genie.application.ordering import OrderingService
    from twiggy_genie.application.persistent_cart import PersistentCartService
    from twiggy_genie.db.commerce_models import Cart, CartItem
    from twiggy_genie.db.models import UserProfile
    from twiggy_genie.domain.models import Dish

    dish = Dish(
        id="D001",
        restaurant_id="R001",
        name="Test Dish",
        veg_type="veg",
        jain_friendly=False,
        spice_level=2,
        allergens=[],
        price=300,
        prep_minutes=15,
        rating=4.2,
    )

    class StubOrdering(OrderingService):
        def __init__(self) -> None:
            pass

        def get_dish(self, dish_id: str) -> Dish:
            assert dish_id == "D001"
            return dish

        def calculate_dish_total(self, dish_id: str, quantity: int = 1) -> int:
            assert dish_id == "D001"
            return dish.price * quantity

    user_id = uuid4()
    cart = Cart(
        id=uuid4(),
        user_id=user_id,
        restaurant_id="R001",
        status="active",
        items=[CartItem(dish_id="D001", quantity=2)],
    )
    profile = UserProfile(
        user_id=user_id,
        city="Chennai",
        diet="veg",
        allergens=[],
        default_budget_rupees=500,
    )

    service = PersistentCartService(session=None, ordering_service=StubOrdering())  # type: ignore[arg-type]
    summary = service.summarize(cart, profile=profile)
    assert summary.subtotal_rupees == 600
    assert summary.default_budget_rupees == 500
    assert summary.exceeds_default_budget is True

    no_profile_summary = service.summarize(cart)
    assert no_profile_summary.default_budget_rupees is None
    assert no_profile_summary.exceeds_default_budget is False
