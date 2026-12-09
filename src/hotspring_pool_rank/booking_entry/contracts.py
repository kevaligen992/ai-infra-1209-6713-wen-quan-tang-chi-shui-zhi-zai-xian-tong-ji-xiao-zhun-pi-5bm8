"""Contracts for the reservation entry: split waitlist batches, streaming scoring, closure triage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hotspring_pool_rank.refill_time_rerank.contracts import FreshnessRerankResult
from hotspring_pool_rank.soak_fine_score.contracts import FineScoringResult
from hotspring_pool_rank.spring_div_mix.contracts import DiversityMixResult


class BookingEntryError(ValueError):
    """Raised when a reservation-entry batch or triage payload is invalid."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


#: Triage decisions for a single reservation under a temporary pool closure.
DECISION_ISSUE_NOW = "ISSUE_NOW"
DECISION_HOLD_REVIEW = "HOLD_REVIEW"
DECISION_REROUTED = "REROUTED"
DECISION_INVALID_REQUEST = "INVALID_REQUEST"

TRIAGE_DECISIONS: tuple[str, ...] = (
    DECISION_ISSUE_NOW,
    DECISION_HOLD_REVIEW,
    DECISION_REROUTED,
    DECISION_INVALID_REQUEST,
)


@dataclass(frozen=True)
class WaitlistLayoutReport:
    """Audit-style description of how a waitlist batch was laid out before canonical merge."""

    shard_count: int
    raw_slot_count: int
    empty_slot_count: int
    masked_slot_count: int
    accepted_pool_count: int
    rejected_count: int
    canonical_pool_ids: tuple[str, ...]
    canonical_order: str = "pool_id_asc"

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_count": self.shard_count,
            "raw_slot_count": self.raw_slot_count,
            "empty_slot_count": self.empty_slot_count,
            "masked_slot_count": self.masked_slot_count,
            "accepted_pool_count": self.accepted_pool_count,
            "rejected_count": self.rejected_count,
            "canonical_pool_ids": list(self.canonical_pool_ids),
            "canonical_order": self.canonical_order,
        }


@dataclass(frozen=True)
class SpringQualityScore:
    """Per-pool mineral/spring quality score bound to one whole-batch Welford bank."""

    pool_id: str
    z_mineral_ppm: float
    z_temp_delta_c: float
    z_occupancy_ratio: float
    mineral_quality_score: float
    valid_mask: bool
    stats_count: int
    stats_mean_ppm: float
    stats_std_ppm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "z_mineral_ppm": round(self.z_mineral_ppm, 12),
            "z_temp_delta_c": round(self.z_temp_delta_c, 12),
            "z_occupancy_ratio": round(self.z_occupancy_ratio, 12),
            "mineral_quality_score": round(self.mineral_quality_score, 12),
            "valid_mask": self.valid_mask,
            "stats_count": self.stats_count,
            "stats_mean_ppm": round(self.stats_mean_ppm, 9),
            "stats_std_ppm": round(self.stats_std_ppm, 9),
        }


@dataclass(frozen=True)
class WaitlistRankOutcome:
    """Canonical result of ranking a (possibly split/shuffled/padded) waitlist batch."""

    request_id: str
    config_hash: str
    policy_version: int
    normalization: str
    layout: WaitlistLayoutReport
    quality_scores: tuple[SpringQualityScore, ...]
    fine_result: FineScoringResult
    diversity_result: DiversityMixResult
    rerank_result: FreshnessRerankResult
    final_pool_ids: tuple[str, ...]
    invariant_fingerprint: str
    rejected_pools: tuple[dict[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "normalization": self.normalization,
            "layout": self.layout.to_dict(),
            "quality_scores": [q.to_dict() for q in self.quality_scores],
            "final_pool_ids": list(self.final_pool_ids),
            "invariant_fingerprint": self.invariant_fingerprint,
            "rejected_pools": list(self.rejected_pools),
            "fine_scoring": self.fine_result.to_dict(),
            "diversity": self.diversity_result.to_dict(),
            "freshness_rerank": self.rerank_result.to_dict(),
        }


@dataclass(frozen=True)
class TemporaryClosure:
    """An operational, time-bounded emergency pool closure (distinct from policy revisions)."""

    closure_id: str
    pool_id: str
    drain_start_utc: Any
    refill_end_utc: Any
    reason: str = "temporary_closure"
    created_utc: str = ""

    def window_dict(self) -> dict[str, str]:
        return {
            "pool_id": self.pool_id,
            "drain_start": self.drain_start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "refill_end": self.refill_end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reason": f"{self.reason}:{self.closure_id}",
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "closure_id": self.closure_id,
            "pool_id": self.pool_id,
            "drain_start": self.drain_start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "refill_end": self.refill_end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reason": self.reason,
            "created_utc": self.created_utc,
        }


@dataclass(frozen=True)
class ClosureDecision:
    """Triage verdict for one reservation under a temporary closure."""

    request_id: str
    guest_id: str
    booking_utc: str
    closure_id: str
    pool_id: str
    closure_covers_booking: bool
    closed_pool_in_current_slate: bool
    decision: str
    reason_code: str
    current_slate_ids: tuple[str, ...] = ()
    issued_slate: dict[str, Any] | None = None
    rerouted_slate: dict[str, Any] | None = None
    excluded_pools: tuple[dict[str, Any], ...] = ()
    error_code: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "guest_id": self.guest_id,
            "booking_utc": self.booking_utc,
            "closure_id": self.closure_id,
            "pool_id": self.pool_id,
            "closure_covers_booking": self.closure_covers_booking,
            "closed_pool_in_current_slate": self.closed_pool_in_current_slate,
            "decision": self.decision,
            "reason_code": self.reason_code,
            "current_slate_ids": list(self.current_slate_ids),
            "issued_slate": self.issued_slate,
            "rerouted_slate": self.rerouted_slate,
            "excluded_pools": list(self.excluded_pools),
            "error_code": self.error_code,
            "message": self.message,
        }


@dataclass(frozen=True)
class ClosureTriageReport:
    """Batch triage outcome: which reservations may be issued immediately."""

    closure: dict[str, Any]
    config_hash: str
    policy_version: int
    mode: str
    total_requests: int
    issue_now_count: int
    hold_review_count: int
    rerouted_count: int
    invalid_request_count: int
    decisions: tuple[ClosureDecision, ...]
    generated_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "closure": self.closure,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "mode": self.mode,
            "total_requests": self.total_requests,
            "issue_now_count": self.issue_now_count,
            "hold_review_count": self.hold_review_count,
            "rerouted_count": self.rerouted_count,
            "invalid_request_count": self.invalid_request_count,
            "decisions": [d.to_dict() for d in self.decisions],
            "generated_utc": self.generated_utc,
        }


@dataclass(frozen=True)
class StreamScoreRow:
    """Compact per-request row from the memory-bounded weekend scoring stream."""

    request_id: str
    status_code: str
    ood_reason: str
    final_pool_ids: tuple[str, ...]
    helmholtz_energy: float
    quality_checksum: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status_code": self.status_code,
            "ood_reason": self.ood_reason,
            "final_pool_ids": list(self.final_pool_ids),
            "helmholtz_energy": round(self.helmholtz_energy, 9),
            "quality_checksum": self.quality_checksum,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Deterministic streaming 10k weekend scoring benchmark and memory accounting."""

    request_count: int
    processed: int
    rank_ok_count: int
    ood_count: int
    no_available_count: int
    elapsed_sec: float
    checksum: str
    peak_tracemalloc_bytes: int
    peak_tracemalloc_mb: float
    peak_rss_bytes: int
    peak_rss_mb: float
    memory_limit_mb: int
    within_memory_limit: bool
    streaming: bool = True
    cache_enabled: bool = False
    archived: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": "weekend_reservation_scoring",
            "request_count": self.request_count,
            "processed": self.processed,
            "rank_ok_count": self.rank_ok_count,
            "ood_count": self.ood_count,
            "no_available_count": self.no_available_count,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "checksum": self.checksum,
            # Canonical memory fields (multiple aliases for tooling/test harnesses).
            "peak_memory_bytes": self.peak_tracemalloc_bytes,
            "peak_memory_mb": round(self.peak_tracemalloc_mb, 3),
            "peak_tracemalloc_bytes": self.peak_tracemalloc_bytes,
            "peak_tracemalloc_mb": round(self.peak_tracemalloc_mb, 3),
            "peak_rss_bytes": self.peak_rss_bytes,
            "peak_rss_mb": round(self.peak_rss_mb, 3),
            "max_rss_mb": round(self.peak_rss_mb, 3),
            "memory_limit_mb": self.memory_limit_mb,
            "limit_mb": self.memory_limit_mb,
            "within_memory_limit": self.within_memory_limit,
            "within_32mb": self.within_memory_limit,
            "streaming": self.streaming,
            "cache_enabled": self.cache_enabled,
            "archived": self.archived,
        }
