"""Data contracts for calibrated fine-ranking logits, probabilities, and OOD status."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class FineScoringError(ValueError):
    """Raised when fine-scoring inputs or parameters are invalid."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class FineRankCandidate:
    pool_id: str
    pool_name: str
    mineral_type: str
    water_temp_c: float
    occupancy_ratio: float
    raw_logit: float
    calibrated_prob: float
    calibrated_prob_decimal: str
    mineral_match_score: float
    temp_fit_score: float
    crowd_comfort_score: float
    valid_mask: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "pool_name": self.pool_name,
            "mineral_type": self.mineral_type,
            "water_temp_c": self.water_temp_c,
            "occupancy_ratio": self.occupancy_ratio,
            "raw_logit": round(self.raw_logit, 9),
            "calibrated_prob": self.calibrated_prob,
            "calibrated_prob_decimal": self.calibrated_prob_decimal,
            "mineral_match_score": round(self.mineral_match_score, 6),
            "temp_fit_score": round(self.temp_fit_score, 6),
            "crowd_comfort_score": round(self.crowd_comfort_score, 6),
            "valid_mask": self.valid_mask,
        }


@dataclass(frozen=True)
class CalibrationMetrics:
    temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float


@dataclass(frozen=True)
class FineScoringResult:
    request_id: str
    config_hash: str
    policy_version: int
    helmholtz_energy: float
    ood_rejected: bool
    ood_reason: str
    decimal_prob_sum: str
    cache_hit: bool
    candidates: tuple[FineRankCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "helmholtz_energy": round(self.helmholtz_energy, 9),
            "ood_rejected": self.ood_rejected,
            "ood_reason": self.ood_reason,
            "decimal_prob_sum": self.decimal_prob_sum,
            "cache_hit": self.cache_hit,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def decimal_unity_sum(probs: list[Decimal]) -> Decimal:
    """Compute exact sum of quantized Decimal probabilities."""
    return sum(probs, Decimal("0"))
