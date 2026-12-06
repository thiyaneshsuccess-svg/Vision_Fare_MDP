"""Fare amounts, in integer minor units: flat or by distance.

Money is never a float here: an amount is whole minor units (paise/cents) so
a charge cannot drift by rounding. Two rules exist, and the config picks
one:

* **flat**: one configured fare per settled journey (``per_km_minor: 0``).
* **distance**: the configured base fare plus a per-kilometre rate, with a
  minimum and an optional maximum. The distance is whole metres from
  ``billing.routes.RouteDistances``, and the per-kilometre part is rounded
  **up**, so a part-kilometre is never given away: ``per_km_minor *
  distance_m / 1000`` is a ceil division of integers, not a float.

Stage-, zone- and concession-based fares are still a later layer and are
deliberately not guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

FLAT = "flat"
DISTANCE = "distance"


def _check_amount(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class FareTable:
    """One configured fare rule, charged once per settled journey."""

    currency: str
    boarding_fare_minor: int
    per_km_minor: int = 0
    minimum_fare_minor: int | None = None
    maximum_fare_minor: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValueError(
                f"currency must be a non-empty string, got {self.currency!r}"
            )
        base = _check_amount(self.boarding_fare_minor, name="boarding_fare_minor")
        per_km = _check_amount(self.per_km_minor, name="per_km_minor")
        minimum = (
            base
            if self.minimum_fare_minor is None
            else _check_amount(
                self.minimum_fare_minor, name="minimum_fare_minor"
            )
        )
        maximum = (
            None
            if self.maximum_fare_minor is None
            else _check_amount(
                self.maximum_fare_minor, name="maximum_fare_minor"
            )
        )
        if maximum is not None and maximum < minimum:
            raise ValueError(
                f"maximum_fare_minor ({maximum}) must be >= "
                f"minimum_fare_minor ({minimum})"
            )
        object.__setattr__(self, "minimum_fare_minor", minimum)
        object.__setattr__(self, "maximum_fare_minor", maximum)

    @property
    def mode(self) -> str:
        """``distance`` when a per-kilometre rate is configured."""
        return DISTANCE if self.per_km_minor > 0 else FLAT

    def fare_minor(self, distance_m: int = 0) -> int:
        """The amount to charge for one journey of ``distance_m`` metres."""
        if isinstance(distance_m, bool) or not isinstance(distance_m, int):
            raise ValueError(
                f"distance_m must be a whole number of metres, got {distance_m!r}"
            )
        if distance_m < 0:
            raise ValueError(f"distance_m must be >= 0, got {distance_m!r}")
        if self.per_km_minor == 0 and distance_m:
            raise ValueError(
                f"this fare is flat, but {distance_m} m was offered; a flat "
                "fare does not depend on distance"
            )
        # Ceil division of integers: a part-kilometre rounds up.
        per_km_part = -(-self.per_km_minor * distance_m // 1000)
        amount = self.boarding_fare_minor + per_km_part
        amount = max(amount, int(self.minimum_fare_minor or 0))
        if self.maximum_fare_minor is not None:
            amount = min(amount, self.maximum_fare_minor)
        return amount
