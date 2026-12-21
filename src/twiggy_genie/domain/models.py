"""Validated domain models matching the supplied JSON dataset."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Restaurant(BaseModel):
    """A restaurant record from ``restaurants.json``."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    city: str
    cuisine: str
    description: str
    lat: float
    lng: float
    rating: float
    open_hours: str
    is_open: bool
    price_band: int


class Dish(BaseModel):
    """A dish record from ``dishes.json``."""

    model_config = ConfigDict(extra="forbid")

    id: str
    restaurant_id: str
    name: str
    veg_type: Literal["veg", "egg", "nonveg"]
    jain_friendly: bool
    spice_level: int = Field(ge=0, le=5)
    allergens: list[str] = Field(default_factory=list)
    price: int = Field(ge=0)
    prep_minutes: int = Field(ge=0)
    rating: float

    @field_validator("allergens", mode="before")
    @classmethod
    def missing_allergens_are_empty(cls, value: object) -> object:
        """Treat absent or null allergen data as no allergens listed."""
        return [] if value is None else value
