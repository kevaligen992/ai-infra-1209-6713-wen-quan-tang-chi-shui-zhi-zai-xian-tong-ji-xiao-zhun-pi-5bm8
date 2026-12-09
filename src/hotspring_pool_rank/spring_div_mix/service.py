"""Public service facade for mineral quota allocation and sliding-window mixing."""

from __future__ import annotations

from typing import Sequence

from hotspring_pool_rank.bather_ctx_in.contracts import BatherBookingContext
from hotspring_pool_rank.soak_fine_score.contracts import FineRankCandidate

from .contracts import DiversityMixResult, QuotaAllocation
from .hamilton_mixer import hamilton_largest_remainder, sliding_window_interleave


def allocate_mineral_quotas(target_slots: int, mineral_shares: dict[str, float]) -> QuotaAllocation:
    """Compute exact integer mineral quotas summing to target_slots."""
    return hamilton_largest_remainder(target_slots=target_slots, shares=mineral_shares)


def mix_mineral_diversity(
    request_id: str,
    candidates: Sequence[FineRankCandidate],
    target_slots: int,
    mineral_shares: dict[str, float],
    sliding_window_size: int = 2,
    max_consecutive_same: int = 1,
) -> DiversityMixResult:
    """Mix ranked candidates to eliminate consecutive identical minerals under Hamilton quotas."""
    allocation = hamilton_largest_remainder(target_slots=target_slots, shares=mineral_shares)
    entries, violations = sliding_window_interleave(
        candidates=candidates,
        quota_alloc=allocation,
        sliding_window_size=sliding_window_size,
        max_consecutive_same=max_consecutive_same,
    )
    return DiversityMixResult(
        request_id=request_id,
        quota_allocation=allocation,
        consecutive_violations=violations,
        entries=entries,
    )


class SpringDiversityService:
    """Service orchestrating mineral diversity mixing for guest booking contexts."""

    def apply_diversity(
        self,
        context: BatherBookingContext,
        candidates: Sequence[FineRankCandidate],
        mineral_shares: dict[str, float],
        sliding_window_size: int = 2,
        max_consecutive_same: int = 1,
        policy_target_slots: int | None = None,
    ) -> DiversityMixResult:
        effective_slots = context.target_slots if context.target_slots > 0 else (policy_target_slots or 7)
        return mix_mineral_diversity(
            request_id=context.request_id,
            candidates=candidates,
            target_slots=effective_slots,
            mineral_shares=mineral_shares,
            sliding_window_size=sliding_window_size,
            max_consecutive_same=max_consecutive_same,
        )
