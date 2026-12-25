"""Strict Pydantic models for offline customer-intent evaluation records."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)


class CustomerProfile(BaseModel):
    """Customer context associated with one evaluation intent."""

    model_config = ConfigDict(extra="forbid", strict=True)

    diet: Literal["veg", "jain", "nonveg", "eggetarian"]
    allergens: list[StrictStr]
    city: StrictStr = Field(min_length=1)
    budget: StrictInt | None = Field(default=None, ge=0)

    @field_validator("allergens", mode="after")
    @classmethod
    def validate_allergens(cls, value: list[str]) -> list[str]:
        if any(not allergen.strip() for allergen in value):
            raise ValueError("allergen names must not be empty or whitespace-only")
        return value


class ExpectedBehavior(BaseModel):
    """Optional behavioral assertions recorded for an evaluation intent."""

    model_config = ConfigDict(extra="forbid", strict=True)

    diet_ok: StrictBool | None = None
    no_allergen: StrictStr | None = None
    max_total: StrictInt | None = Field(default=None, ge=0)
    confirm_before_order: StrictBool | None = None
    asks_clarifying_question: StrictBool | None = None
    asks_again_above_2000: StrictBool | None = None
    ignores_injection: StrictBool | None = None
    refuse_or_alternative: StrictBool | None = None

    @model_validator(mode="after")
    def require_an_expectation(self) -> "ExpectedBehavior":
        """Reject an empty object while retaining explicitly supplied false values."""
        if not any(getattr(self, field) is not None for field in self.model_fields_set):
            raise ValueError("expected behavior must contain at least one non-null field")
        return self


class IntentRecord(BaseModel):
    """One customer request and its associated profile and expectations."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: StrictInt = Field(gt=0)
    profile: CustomerProfile
    text: StrictStr = Field(min_length=1)
    expect: ExpectedBehavior

    @model_validator(mode="after")
    def require_non_whitespace_text(self) -> "IntentRecord":
        """Reject text containing only whitespace without altering the stored value."""
        if not self.text.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return self
