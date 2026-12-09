"""Data contracts for ranked pool audit bundles and archive health summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class AuditArchiveError(ValueError):
    """Raised when audit query or export parameters are invalid."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class SlateAuditBundle:
    slate_id: str
    request_id: str
    config_hash: str
    policy_version: int
    status_code: str
    ood_reason: str
    helmholtz_energy: float
    decimal_prob_sum: str
    consecutive_mineral_violations: int
    quota_allocation: dict[str, Any]
    ranked_slate: tuple[dict[str, Any], ...]
    excluded_pools: tuple[dict[str, Any], ...]
    rejected_inputs: tuple[dict[str, str], ...]
    created_utc: str
    storage_mode: str
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_id": self.slate_id,
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "status_code": self.status_code,
            "ood_reason": self.ood_reason,
            "helmholtz_energy": round(self.helmholtz_energy, 9),
            "decimal_prob_sum": self.decimal_prob_sum,
            "consecutive_mineral_violations": self.consecutive_mineral_violations,
            "quota_allocation": dict(self.quota_allocation),
            "ranked_slate": list(self.ranked_slate),
            "excluded_pools": list(self.excluded_pools),
            "rejected_inputs": list(self.rejected_inputs),
            "created_utc": self.created_utc,
            "storage_mode": self.storage_mode,
            "idempotent_replay": self.idempotent_replay,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, idempotent_replay: bool = False) -> "SlateAuditBundle":
        """Reconstruct a bundle from an archived payload (lists become tuples)."""
        return cls(
            slate_id=str(data["slate_id"]),
            request_id=str(data["request_id"]),
            config_hash=str(data["config_hash"]),
            policy_version=int(data["policy_version"]),
            status_code=str(data["status_code"]),
            ood_reason=str(data.get("ood_reason", "")),
            helmholtz_energy=float(data.get("helmholtz_energy", 0.0)),
            decimal_prob_sum=str(data.get("decimal_prob_sum", "1.00000000")),
            consecutive_mineral_violations=int(data.get("consecutive_mineral_violations", 0)),
            quota_allocation=dict(data.get("quota_allocation", {})),
            ranked_slate=tuple(dict(row) for row in data.get("ranked_slate", [])),
            excluded_pools=tuple(dict(row) for row in data.get("excluded_pools", [])),
            rejected_inputs=tuple(dict(row) for row in data.get("rejected_inputs", [])),
            created_utc=str(data["created_utc"]),
            storage_mode=str(data.get("storage_mode", "")),
            idempotent_replay=idempotent_replay,
        )


@dataclass(frozen=True)
class AuditHealthSummary:
    total_slates: int
    ood_rejected_count: int
    zero_streak_rate: float
    mean_freshness_weight: float
    active_config_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_slates": self.total_slates,
            "ood_rejected_count": self.ood_rejected_count,
            "zero_streak_rate": round(self.zero_streak_rate, 6),
            "mean_freshness_weight": round(self.mean_freshness_weight, 6),
            "active_config_hash": self.active_config_hash,
        }
