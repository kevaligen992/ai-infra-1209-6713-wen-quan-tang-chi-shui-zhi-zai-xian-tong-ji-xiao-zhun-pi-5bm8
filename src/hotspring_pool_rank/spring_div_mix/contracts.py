"""Data contracts for mineral quota conservation and sliding-window diversity mixing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class DiversityMixError(ValueError):
    """Raised when quota weights or diversity window parameters are invalid."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class QuotaAllocation:
    target_slots: int
    quotas: dict[str, int]
    remainders: dict[str, float]
    total_allocated: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_slots": self.target_slots,
            "quotas": dict(self.quotas),
            "remainders": {k: round(v, 6) for k, v in self.remainders.items()},
            "total_allocated": self.total_allocated,
        }


@dataclass(frozen=True)
class MixedPoolEntry:
    rank_pos: int
    pool_id: str
    pool_name: str
    mineral_type: str
    raw_logit: float
    calibrated_prob: float
    diversity_adjusted_score: float
    quota_matched: bool
    window_relaxed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_pos": self.rank_pos,
            "pool_id": self.pool_id,
            "pool_name": self.pool_name,
            "mineral_type": self.mineral_type,
            "raw_logit": round(self.raw_logit, 9),
            "calibrated_prob": self.calibrated_prob,
            "diversity_adjusted_score": round(self.diversity_adjusted_score, 9),
            "quota_matched": self.quota_matched,
            "window_relaxed": self.window_relaxed,
        }


@dataclass(frozen=True)
class DiversityMixResult:
    request_id: str
    quota_allocation: QuotaAllocation
    consecutive_violations: int
    entries: tuple[MixedPoolEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "quota_allocation": self.quota_allocation.to_dict(),
            "consecutive_violations": self.consecutive_violations,
            "entries": [e.to_dict() for e in self.entries],
        }
