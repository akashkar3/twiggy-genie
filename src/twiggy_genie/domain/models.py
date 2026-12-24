"""Validated domain models matching the supplied JSON dataset."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr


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

    id: StrictStr
    restaurant_id: StrictStr
    name: StrictStr
    veg_type: Literal["veg", "egg", "nonveg"]
    jain_friendly: StrictBool
    spice_level: StrictInt = Field(ge=0, le=5)
    allergens: list[StrictStr] | None = None
    price: StrictInt = Field(ge=0)
    prep_minutes: StrictInt = Field(ge=0)
    rating: float
