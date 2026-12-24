"""Strict request and response schemas for authenticated order operations."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

OrderStatus = Literal[
    "PLACED",
    "ACCEPTED",
    "PREPARING",
    "OUT_FOR_DELIVERY",
    "DELIVERED",
    "CANCELLED",
]


class OrderCreate(BaseModel):
    """Empty order creation request; identity, prices, status and totals are server-derived."""

    model_config = ConfigDict(extra="forbid", strict=True)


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
