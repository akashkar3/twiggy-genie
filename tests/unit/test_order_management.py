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
