"""Hamilton largest-remainder quota allocation and sliding-window mineral interleaving."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Sequence

from hotspring_pool_rank.soak_fine_score.contracts import FineRankCandidate

from .contracts import DiversityMixError, MixedPoolEntry, QuotaAllocation


def hamilton_largest_remainder(target_slots: int, shares: dict[str, float]) -> QuotaAllocation:
    """Allocate integer mineral quotas via Hamilton largest-remainder with exact slot conservation."""
    if isinstance(target_slots, bool) or not isinstance(target_slots, int) or target_slots < 0:
        raise DiversityMixError("ERR_INVALID_TARGET_SLOTS", f"target_slots must be >= 0, got {target_slots}.")
    if not shares:
        raise DiversityMixError("ERR_EMPTY_SHARES", "Mineral shares mapping cannot be empty.")

    dec_shares: dict[str, Decimal] = {}
    for key, raw_val in shares.items():
        if not math.isfinite(raw_val) or raw_val < 0.0:
            raise DiversityMixError("ERR_INVALID_SHARE", f"Invalid share for '{key}': {raw_val}")
        dec_shares[key] = Decimal(str(raw_val))

    total_share = sum(dec_shares.values(), Decimal("0"))
    if total_share <= Decimal("0"):
        raise DiversityMixError("ERR_ZERO_SHARE_SUM", "Total mineral shares must be positive.")

    quotas: dict[str, int] = {}
    remainders: dict[str, float] = {}
    slots_dec = Decimal(target_slots)

    for key, val in dec_shares.items():
        exact = slots_dec * (val / total_share)
        floored = int(exact // Decimal("1"))
        quotas[key] = floored
        remainders[key] = float(exact - Decimal(floored))

    leftover = target_slots - sum(quotas.values())
    if leftover > 0:
        ranked_keys = sorted(dec_shares.keys(), key=lambda k: (-remainders[k], k))
        for key in ranked_keys[:leftover]:
            quotas[key] += 1

    total_allocated = sum(quotas.values())
    if total_allocated != target_slots:
        raise DiversityMixError(
            "ERR_QUOTA_CONSERVATION",
            f"Allocated slots ({total_allocated}) != target_slots ({target_slots}).",
        )
    return QuotaAllocation(
        target_slots=target_slots,
        quotas=quotas,
        remainders=remainders,
        total_allocated=total_allocated,
    )


def _window_allows_mineral(
    selected_minerals: Sequence[str],
    candidate_mineral: str,
    sliding_window_size: int,
    max_consecutive_same: int,
) -> bool:
    if sliding_window_size <= 1:
        return True
    recent = selected_minerals[-(sliding_window_size - 1):]
    same_in_window = sum(1 for m in recent if m == candidate_mineral)
    return same_in_window < max_consecutive_same


def count_consecutive_violations(minerals: Sequence[str], max_consecutive_same: int = 1) -> int:
    """Count adjacent runs exceeding max_consecutive_same identical mineral types."""
    if not minerals:
        return 0
    violations = 0
    run_len = 1
    for idx in range(1, len(minerals)):
        if minerals[idx] == minerals[idx - 1]:
            run_len += 1
            if run_len > max_consecutive_same:
                violations += 1
        else:
            run_len = 1
    return violations


def sliding_window_interleave(
    candidates: Sequence[FineRankCandidate],
    quota_alloc: QuotaAllocation,
    sliding_window_size: int = 2,
    max_consecutive_same: int = 1,
) -> tuple[tuple[MixedPoolEntry, ...], int]:
    """Select and order pools respecting mineral quotas and anti-streak sliding window."""
    if sliding_window_size < 1 or max_consecutive_same < 1:
        raise DiversityMixError("ERR_INVALID_WINDOW_PARAM", "sliding_window_size and max_consecutive_same must be >= 1.")

    pool_list = [c for c in candidates if c.valid_mask]
    pool_list.sort(key=lambda item: (-item.raw_logit, item.pool_id))

    target_count = min(quota_alloc.target_slots, len(pool_list))
    remaining_quota = dict(quota_alloc.quotas)
    remaining_items = list(pool_list)
    selected_entries: list[MixedPoolEntry] = []
    selected_minerals: list[str] = []

    for pos in range(1, target_count + 1):
        chosen_idx: int | None = None
        quota_matched = False
        window_relaxed = False

        # Priority 1: satisfies both remaining mineral quota and sliding-window non-streak rule.
        for idx, item in enumerate(remaining_items):
            if remaining_quota.get(item.mineral_type, 0) > 0 and _window_allows_mineral(
                selected_minerals, item.mineral_type, sliding_window_size, max_consecutive_same
            ):
                chosen_idx = idx
                quota_matched = True
                break

        # Priority 2: satisfies sliding-window non-streak rule even if mineral quota exhausted.
        if chosen_idx is None:
            for idx, item in enumerate(remaining_items):
                if _window_allows_mineral(
                    selected_minerals, item.mineral_type, sliding_window_size, max_consecutive_same
                ):
                    chosen_idx = idx
                    quota_matched = remaining_quota.get(item.mineral_type, 0) > 0
                    break

        # Priority 3: prefers remaining quota even if sliding window must relax (homogeneous pool tail).
        if chosen_idx is None:
            for idx, item in enumerate(remaining_items):
                if remaining_quota.get(item.mineral_type, 0) > 0:
                    chosen_idx = idx
                    quota_matched = True
                    window_relaxed = True
                    break

        # Priority 4: highest remaining logit fallback.
        if chosen_idx is None:
            chosen_idx = 0
            window_relaxed = True

        chosen = remaining_items.pop(chosen_idx)
        if remaining_quota.get(chosen.mineral_type, 0) > 0:
            remaining_quota[chosen.mineral_type] -= 1
        selected_minerals.append(chosen.mineral_type)

        # Preserve monotone order tie-breaker bonus when quota matched.
        div_score = chosen.raw_logit + (0.05 if quota_matched else 0.0) - (0.25 if window_relaxed else 0.0)
        selected_entries.append(
            MixedPoolEntry(
                rank_pos=pos,
                pool_id=chosen.pool_id,
                pool_name=chosen.pool_name,
                mineral_type=chosen.mineral_type,
                raw_logit=chosen.raw_logit,
                calibrated_prob=chosen.calibrated_prob,
                diversity_adjusted_score=div_score,
                quota_matched=quota_matched,
                window_relaxed=window_relaxed,
            )
        )

    violations = count_consecutive_violations(selected_minerals, max_consecutive_same=max_consecutive_same)
    return tuple(selected_entries), violations
