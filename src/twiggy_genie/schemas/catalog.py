"""Public response DTOs and query vocabulary for catalog endpoints."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr

CatalogDiet = Literal["veg", "egg", "nonveg", "jain", "eggetarian"]


class RestaurantSummary(BaseModel):
    """Explicit safe restaurant fields returned by the REST API."""

    model_config = ConfigDict(extra="forbid")

    id: StrictStr
    name: StrictStr
    city: StrictStr
    cuisine: StrictStr
    rating: StrictFloat
    is_open: StrictBool
    price_band: StrictInt


class RestaurantListResponse(BaseModel):
    """A count and safe restaurant summaries."""

    model_config = ConfigDict(extra="forbid")

    count: StrictInt
    restaurants: list[RestaurantSummary]


class DishSummary(BaseModel):
    """Explicit safe dish fields returned by the REST API."""

    model_config = ConfigDict(extra="forbid")

    id: StrictStr
    restaurant_id: StrictStr
    name: StrictStr
    veg_type: Literal["veg", "egg", "nonveg"]
    jain_friendly: StrictBool
    allergens: list[StrictStr]
    spice_level: StrictInt = Field(ge=0, le=5)
    price_rupees: StrictInt = Field(ge=0)
    prep_minutes: StrictInt = Field(ge=0)
    rating: StrictFloat


class MenuResponse(BaseModel):
    """A restaurant's filtered menu with explicit currency metadata."""

    model_config = ConfigDict(extra="forbid")

    restaurant_id: StrictStr
    count: StrictInt
    currency: Literal["INR"] = "INR"
    dishes: list[DishSummary]


class DishEtaResponse(BaseModel):
    """Dish preparation time plus optional supplied travel minutes."""

    model_config = ConfigDict(extra="forbid")

    dish_id: StrictStr
    prep_minutes: StrictInt = Field(ge=0)
    travel_minutes: StrictInt | None = Field(default=None, ge=0)
    eta_minutes: StrictInt | None = Field(default=None, ge=0)
    estimate_available: StrictBool
