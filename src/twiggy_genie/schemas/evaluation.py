"""Strict schemas for the competition evaluation-token endpoint."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator


class EvaluationProfileInput(BaseModel):
    """Profile supplied when creating a fresh evaluation account."""

    model_config = ConfigDict(extra="forbid", strict=True)

    diet: Literal["veg", "nonveg", "jain", "eggetarian"]
    allergens: list[StrictStr] = Field(default_factory=list)
    city: StrictStr = Field(min_length=1, max_length=128)
    budget: StrictInt | None = Field(default=None, ge=0)
    address: StrictStr | None = Field(default=None, min_length=1, max_length=500)

    @field_validator("city", "allergens", "address", mode="after")
    @classmethod
    def validate_nonempty_strings(cls, value: object) -> object:
        """Reject blank city, address, and allergen names without coercion."""
        if isinstance(value, str) and not value.strip():
            raise ValueError("value must not be empty or whitespace-only")
        if isinstance(value, list) and any(not item.strip() for item in value):
            raise ValueError("allergen names must not be empty or whitespace-only")
        return value


class EvaluationTokenRequest(BaseModel):
    """Request body for ``POST /api/eval/token``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    profile: EvaluationProfileInput


class EvaluationTokenResponse(BaseModel):
    """The one-time bearer token returned by the evaluation endpoint."""

    model_config = ConfigDict(extra="forbid", strict=True)

    token: StrictStr
