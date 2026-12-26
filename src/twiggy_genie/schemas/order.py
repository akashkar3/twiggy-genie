"""Strict request and response schemas for authenticated order operations."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr

OrderStatus = Literal[
    "PLACED",
    "ACCEPTED",
    "PREPARING",
    "OUT_FOR_DELIVERY",
    "DELIVERED",
    "CANCELLED",
]


class OrderCreate(BaseModel):
    """Strict order request; a low-value order may use compatibility creation, high-value requires confirmation."""

    model_config = ConfigDict(extra="forbid", strict=True)
    confirmation_id: StrictStr | None = Field(default=None, exclude=True)


class OrderItemResponse(BaseModel):
    """Immutable order-item snapshot returned to the authenticated owner."""

    model_config = ConfigDict(extra="forbid", strict=True)

    dish_id: StrictStr
    dish_name: StrictStr
    quantity: StrictInt
    unit_price_rupees: StrictInt
    line_total_rupees: StrictInt


class OrderResponse(BaseModel):
    """Consistent order representation with snapshots and timestamps."""

    model_config = ConfigDict(extra="forbid", strict=True)

    order_id: StrictStr
    restaurant_id: StrictStr
    status: OrderStatus
    items: list[OrderItemResponse]
    total_rupees: StrictInt
    currency: Literal["INR"] = "INR"
    delivery_address: StrictStr
    created_at: datetime
    updated_at: datetime


class OrderTrackResponse(BaseModel):
    """Minimal ownership-safe order tracking representation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    order_id: StrictStr
    status: OrderStatus
    updated_at: datetime


class OrderListResponse(BaseModel):
    """Authenticated order-history envelope."""

    model_config = ConfigDict(extra="forbid", strict=True)

    orders: list[OrderResponse]


class OrderPreviewRequest(BaseModel):
    """Explicit high-value consent request for previewing an active cart."""

    model_config = ConfigDict(extra="forbid", strict=True)
    high_value_confirmed: StrictBool = False


class OrderPreviewResponse(BaseModel):
    """Server-derived preview snapshot and confirmation state."""

    model_config = ConfigDict(extra="forbid", strict=True)
    confirmation_id: StrictStr
    cart_id: StrictStr
    restaurant_id: StrictStr
    items: list[OrderItemResponse]
    total_rupees: StrictInt
    currency: Literal["INR"] = "INR"
    delivery_address: StrictStr
    expires_at: datetime
    high_value_confirmation_required: StrictBool
    high_value_confirmed: StrictBool
    default_budget_rupees: StrictInt | None = None
    exceeds_default_budget: StrictBool = False
