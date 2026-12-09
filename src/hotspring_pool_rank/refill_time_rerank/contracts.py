"""Contracts for cleaning closure exclusions and freshness-weighted final pool slates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class FreshnessRerankError(ValueError):
    """Raised when freshness decay or cleaning-window parameters are invalid."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class ExcludedPoolRecord:
    pool_id: str
    pool_name: str
    mineral_type: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "pool_name": self.pool_name,
            "mineral_type": self.mineral_type,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RerankedPoolSlot:
    final_rank: int
    pool_id: str
    pool_name: str
    mineral_type: str
    hours_since_refill: float
    freshness_weight: float
    diversity_adjusted_score: float
    final_score: float
    calibrated_prob: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "pool_id": self.pool_id,
            "pool_name": self.pool_name,
            "mineral_type": self.mineral_type,
            "hours_since_refill": round(self.hours_since_refill, 4),
            "freshness_weight": round(self.freshness_weight, 6),
            "diversity_adjusted_score": round(self.diversity_adjusted_score, 6),
            "final_score": round(self.final_score, 6),
            "calibrated_prob": self.calibrated_prob,
        }


@dataclass(frozen=True)
class FreshnessRerankResult:
    request_id: str
    config_hash: str
    policy_version: int
    booking_utc: str
    consecutive_mineral_violations: int
    cache_hit: bool
    ranked_slate: tuple[RerankedPoolSlot, ...]
    excluded_pools: tuple[ExcludedPoolRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "booking_utc": self.booking_utc,
            "consecutive_mineral_violations": self.consecutive_mineral_violations,
            "cache_hit": self.cache_hit,
            "ranked_slate": [s.to_dict() for s in self.ranked_slate],
            "excluded_pools": [e.to_dict() for e in self.excluded_pools],
        }
