"""Pydantic models for in-memory cart data."""

from pydantic import BaseModel, ConfigDict, Field


class CartItem(BaseModel):
    """A dish identifier and positive quantity stored in a cart."""

    model_config = ConfigDict(extra="forbid")

    dish_id: str
    quantity: int = Field(gt=0, strict=True)


class Cart(BaseModel):
    """A cart that may not yet be associated with a restaurant."""

    model_config = ConfigDict(extra="forbid")

    cart_id: str
    restaurant_id: str | None = None
    items: list[CartItem] = Field(default_factory=list)
