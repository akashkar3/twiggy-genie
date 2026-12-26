"""Strict request and response schemas for authenticated cart operations."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, field_validator


class CartItemCreate(BaseModel):
    """Client-selectable dish and quantity; prices are never accepted."""

    model_config = ConfigDict(extra="forbid", strict=True)

    dish_id: StrictStr = Field(min_length=1, max_length=64)
    quantity: StrictInt = Field(default=1, gt=0)

    @field_validator("dish_id")
    @classmethod
    def normalize_dish_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("dish_id must be a non-empty string")
        return normalized


class CartItemQuantityUpdate(BaseModel):
    """Replacement quantity for an existing cart item."""

    model_config = ConfigDict(extra="forbid", strict=True)

    quantity: StrictInt = Field(gt=0)


class CartLineResponse(BaseModel):
    """One cart line enriched with trusted dataset details."""

    model_config = ConfigDict(extra="forbid", strict=True)

    dish_id: StrictStr
    dish_name: StrictStr
    quantity: StrictInt
    unit_price_rupees: StrictInt
    line_total_rupees: StrictInt


class CartResponse(BaseModel):
    """Safe view of the authenticated user's active cart."""

    model_config = ConfigDict(extra="forbid", strict=True)

    cart_id: StrictStr
    restaurant_id: StrictStr | None
    status: Literal["active"]
    items: list[CartLineResponse]
    subtotal_rupees: StrictInt
    currency: Literal["INR"] = "INR"
    default_budget_rupees: StrictInt | None = None
    exceeds_default_budget: StrictBool = False
