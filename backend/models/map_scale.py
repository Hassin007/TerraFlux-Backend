"""The color scale displayed on the interactive climate map."""

from typing import Self

from pydantic import BaseModel, Field, FiniteFloat, model_validator


class MapColorStop(BaseModel):
    value: FiniteFloat
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    label: str | None = Field(default=None, max_length=32)
    show_tick: bool = False


class MapColorScale(BaseModel):
    unit: str = Field(max_length=32)
    stops: list[MapColorStop] = Field(min_length=2, max_length=64)

    @model_validator(mode="after")
    def validate_stop_order(self) -> Self:
        if any(left.value >= right.value for left, right in zip(self.stops, self.stops[1:])):
            raise ValueError("Map color stops must have strictly increasing values.")
        return self
