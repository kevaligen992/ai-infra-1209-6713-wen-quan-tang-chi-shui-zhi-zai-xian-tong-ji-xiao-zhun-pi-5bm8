"""Contracts for versioned ranking policies, cleaning windows, and mutation receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class PolicyValidationError(ValueError):
    """Raised when a ranking policy or cleaning window payload is malformed."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class RankingPolicyConfig:
    version: int
    policy_tag: str
    config_hash: str
    weights: dict[str, float]
    temperature: float
    ood_energy_threshold: float
    min_spa_intent_score: float
    decimal_quantum: str
    sliding_window_size: int
    max_consecutive_same_mineral: int
    target_slots: int
    mineral_shares: dict[str, float]
    decay_half_life_hours: float
    freshness_blend_alpha: float
    max_stale_hours: float
    welford_priors: dict[str, dict[str, float | int]]
    cleaning_windows: tuple[dict[str, str], ...] = field(default_factory=tuple)
    storage_mode: str = "SQLITE_WAL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "policy_tag": self.policy_tag,
            "config_hash": self.config_hash,
            "weights": dict(self.weights),
            "calibration": {
                "temperature": self.temperature,
                "ood_energy_threshold": self.ood_energy_threshold,
                "min_spa_intent_score": self.min_spa_intent_score,
                "decimal_quantum": self.decimal_quantum,
            },
            "diversity": {
                "sliding_window_size": self.sliding_window_size,
                "max_consecutive_same_mineral": self.max_consecutive_same_mineral,
                "target_slots": self.target_slots,
                "mineral_shares": dict(self.mineral_shares),
            },
            "freshness": {
                "decay_half_life_hours": self.decay_half_life_hours,
                "freshness_blend_alpha": self.freshness_blend_alpha,
                "max_stale_hours": self.max_stale_hours,
            },
            "welford_priors": dict(self.welford_priors),
            "cleaning_windows": list(self.cleaning_windows),
            "storage_mode": self.storage_mode,
        }


@dataclass(frozen=True)
class VaultMutationReceipt:
    action: str
    previous_version: int
    active_version: int
    config_hash: str
    policy_tag: str
    invalidated_stages: tuple[str, ...]
    storage_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "previous_version": self.previous_version,
            "active_version": self.active_version,
            "config_hash": self.config_hash,
            "policy_tag": self.policy_tag,
            "invalidated_stages": list(self.invalidated_stages),
            "storage_mode": self.storage_mode,
        }
