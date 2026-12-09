"""Data contracts and domain error types for guest booking context ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

ALLOWED_MINERAL_TYPES: tuple[str, ...] = ("sulfur", "bicarbonate", "radon", "saline")
PREFERENCE_VALUES: tuple[str, ...] = ALLOWED_MINERAL_TYPES + ("any",)

MINERAL_ALIAS_MAP: dict[str, str] = {
    "sulfur": "sulfur",
    "sulphur": "sulfur",
    "硫磺": "sulfur",
    "硫泉": "sulfur",
    "bicarbonate": "bicarbonate",
    "carbonate": "bicarbonate",
    "soda": "bicarbonate",
    "碳酸": "bicarbonate",
    "重碳酸": "bicarbonate",
    "苏打": "bicarbonate",
    "radon": "radon",
    "氡": "radon",
    "氡泉": "radon",
    "saline": "saline",
    "salt": "saline",
    "brine": "saline",
    "盐": "saline",
    "海盐": "saline",
    "盐泉": "saline",
    "any": "any",
    "all": "any",
    "不限": "any",
}


class BatherInputError(ValueError):
    """Structured validation error for guest booking or pool candidate payloads."""

    def __init__(self, error_code: str, message: str, field_name: str = "") -> None:
        super().__init__(message)
        self.error_code = error_code
        self.field_name = field_name


@dataclass(frozen=True)
class DrainWindowSpec:
    drain_start_utc: datetime
    refill_end_utc: datetime
    reason: str = "scheduled_cleaning"


@dataclass(frozen=True)
class PoolCandidate:
    pool_id: str
    pool_name: str
    mineral_type: str
    mineral_ppm: float
    water_temp_c: float
    occupancy_ratio: float
    capacity: int
    base_logit: float
    latest_refill_utc: datetime
    drain_windows: tuple[DrainWindowSpec, ...] = ()
    valid_mask: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "pool_name": self.pool_name,
            "mineral_type": self.mineral_type,
            "mineral_ppm": self.mineral_ppm,
            "water_temp_c": self.water_temp_c,
            "occupancy_ratio": self.occupancy_ratio,
            "capacity": self.capacity,
            "base_logit": self.base_logit,
            "latest_refill_utc": self.latest_refill_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "valid_mask": self.valid_mask,
        }


@dataclass(frozen=True)
class BatherBookingContext:
    request_id: str
    guest_id: str
    query_text: str
    mineral_preference: str
    temp_min_c: float
    temp_max_c: float
    crowd_tolerance: float
    booking_utc: datetime
    target_slots: int
    spa_intent_score: float

    @property
    def preferred_midpoint_temp_c(self) -> float:
        return (self.temp_min_c + self.temp_max_c) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "guest_id": self.guest_id,
            "query_text": self.query_text,
            "mineral_preference": self.mineral_preference,
            "temp_min_c": self.temp_min_c,
            "temp_max_c": self.temp_max_c,
            "crowd_tolerance": self.crowd_tolerance,
            "booking_utc": self.booking_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target_slots": self.target_slots,
            "spa_intent_score": round(self.spa_intent_score, 6),
        }


@dataclass(frozen=True)
class ParsedBookingEnvelope:
    context: BatherBookingContext
    pools: tuple[PoolCandidate, ...]
    rejected_pools: tuple[dict[str, str], ...] = field(default_factory=tuple)
