"""Reservation-entry waitlist batching with partition/shuffle/padding invariance.

The booking entry may receive one logical waitlist (候补汤池) catalog as a single list,
as several sharded batches, in arbitrary order, or with empty/masked filler slots. This
module canonicalizes every layout into the same ordered logical batch, fits ONE global
Welford bank over it (or merges per-shard banks), and runs the existing fine-score →
diversity → freshness pipeline exactly once over the canonical union. Therefore the
per-pool mineral quality scores and the final ranked pool list are independent of how
the entry was split, reordered, or padded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Sequence

from hotspring_pool_rank.bather_ctx_in.contracts import (
    BatherBookingContext,
    PoolCandidate,
)
from hotspring_pool_rank.bather_ctx_in.context_parser import build_pool_candidate
from hotspring_pool_rank.mineral_welford.welford_scaler import (
    OnlineWelfordAccumulator,
    fit_welford_bank,
    transform_with_frozen_bank,
)
from hotspring_pool_rank.refill_time_rerank.service import RefillTimeRerankService
from hotspring_pool_rank.soak_fine_score.service import (
    build_feature_samples,
    score_fine_candidates,
)
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig
from hotspring_pool_rank.spring_div_mix.service import SpringDiversityService

from .contracts import (
    SpringQualityScore,
    WaitlistLayoutReport,
    WaitlistRankOutcome,
    BookingEntryError,
)

NORMALIZATION_WHOLE_BATCH = "whole_batch"
NORMALIZATION_POLICY_PRIORS = "policy_priors"
VALID_NORMALIZATIONS: tuple[str, ...] = (
    NORMALIZATION_WHOLE_BATCH,
    NORMALIZATION_POLICY_PRIORS,
)


@dataclass(frozen=True)
class ParsedWaitlist:
    pools: tuple[PoolCandidate, ...]
    shards: tuple[tuple[PoolCandidate, ...], ...]
    layout: WaitlistLayoutReport
    rejected: tuple[dict[str, str], ...]


def _is_empty_slot(item: Any) -> bool:
    if item is None:
        return True
    if isinstance(item, dict) and not item:
        return True
    return False


def _coerce_pool(item: Any, index: int) -> PoolCandidate:
    if isinstance(item, PoolCandidate):
        return item
    if isinstance(item, dict):
        return build_pool_candidate(item)
    raise BookingEntryError(
        "ERR_INVALID_WAITLIST_SLOT",
        f"Waitlist slot at index {index} must be a pool record object, got {type(item).__name__}.",
    )


def _extract_shards(raw_waitlist: Any) -> list[Any]:
    """Normalize the many accepted wire shapes into a list of raw shard lists."""
    if isinstance(raw_waitlist, dict):
        for key in ("batches", "shards", "waitlist_batches", "partitions", "chunks"):
            if key in raw_waitlist:
                value = raw_waitlist[key]
                if isinstance(value, list):
                    return list(value)
        # A single pool-shaped dict is not a waitlist collection; caller error.
        raise BookingEntryError(
            "ERR_INVALID_WAITLIST_LAYOUT",
            "Waitlist object must contain a 'batches'/'shards' list or be a pool array.",
        )
    if not isinstance(raw_waitlist, list):
        raise BookingEntryError(
            "ERR_INVALID_WAITLIST_LAYOUT",
            "Waitlist must be a list of pool records or a list of pool-batch lists.",
        )
    if raw_waitlist and all(isinstance(shard, list) for shard in raw_waitlist):
        return list(raw_waitlist)
    return [list(raw_waitlist)]


def parse_waitlist_layout(raw_waitlist: Any) -> ParsedWaitlist:
    """Parse split/shuffled/padded waitlist input into a canonical pool tuple.

    Empty slots (``None`` or ``{}``) are counted and skipped; ``valid_mask=False``
    filler records are retained as masked candidates; malformed/duplicate rows are
    isolated into ``rejected`` exactly like the main catalog ingestion.
    """
    raw_shards = _extract_shards(raw_waitlist)

    parsed_shards: list[tuple[PoolCandidate, ...]] = []
    accepted: list[PoolCandidate] = []
    rejected: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    raw_slot_count = 0
    empty_slot_count = 0
    masked_slot_count = 0

    for shard in raw_shards:
        if not isinstance(shard, list):
            # A shard that is itself a single pool record was likely passed as a flat
            # list mixed with... be lenient: treat non-list shard as one slot group.
            shard = [shard]
        shard_pools: list[PoolCandidate] = []
        for idx, item in enumerate(shard):
            raw_slot_count += 1
            if _is_empty_slot(item):
                empty_slot_count += 1
                continue
            try:
                candidate = _coerce_pool(item, idx)
            except Exception as exc:  # isolate bad rows, keep the batch alive
                pid = str(item.get("pool_id", f"slot:{idx}")) if isinstance(item, dict) else f"slot:{idx}"
                code = getattr(exc, "error_code", "ERR_INVALID_WAITLIST_SLOT")
                rejected.append({"pool_id": pid, "error_code": code, "message": str(exc)})
                continue
            if candidate.pool_id in seen_ids:
                rejected.append(
                    {
                        "pool_id": candidate.pool_id,
                        "error_code": "ERR_DUPLICATE_POOL_ID",
                        "message": f"Duplicate waitlist pool_id '{candidate.pool_id}'.",
                    }
                )
                continue
            seen_ids.add(candidate.pool_id)
            if not candidate.valid_mask:
                masked_slot_count += 1
            shard_pools.append(candidate)
            accepted.append(candidate)
        parsed_shards.append(tuple(shard_pools))

    if not accepted:
        raise BookingEntryError(
            "ERR_NO_VALID_WAITLIST_POOLS",
            "Waitlist batch contains no usable pool candidates after layout parsing.",
        )

    # Canonical order: pool_id ascending makes reductions bit-stable across shuffles.
    canonical = tuple(sorted(accepted, key=lambda p: p.pool_id))
    layout = WaitlistLayoutReport(
        shard_count=len(raw_shards),
        raw_slot_count=raw_slot_count,
        empty_slot_count=empty_slot_count,
        masked_slot_count=masked_slot_count,
        accepted_pool_count=len(canonical),
        rejected_count=len(rejected),
        canonical_pool_ids=tuple(p.pool_id for p in canonical),
    )
    return ParsedWaitlist(
        pools=canonical,
        shards=tuple(parsed_shards),
        layout=layout,
        rejected=tuple(rejected),
    )


def compute_quality_scores(
    context: BatherBookingContext,
    pools: Sequence[PoolCandidate],
    bank: dict[str, OnlineWelfordAccumulator],
    stats_snapshot: dict[str, Any] | None = None,
) -> tuple[SpringQualityScore, ...]:
    """Compute per-pool mineral quality scores from one frozen global Welford bank."""
    samples = build_feature_samples(context, pools)
    rows = transform_with_frozen_bank(samples, bank, eps=1e-8, used_frozen_priors=False)
    ppm_stats = bank["mineral_ppm"].snapshot(eps=1e-8)
    scores: list[SpringQualityScore] = []
    for pool, row in zip(pools, rows):
        if not pool.valid_mask:
            scores.append(
                SpringQualityScore(
                    pool_id=pool.pool_id,
                    z_mineral_ppm=0.0,
                    z_temp_delta_c=0.0,
                    z_occupancy_ratio=0.0,
                    mineral_quality_score=0.0,
                    valid_mask=False,
                    stats_count=ppm_stats.count,
                    stats_mean_ppm=ppm_stats.mean,
                    stats_std_ppm=ppm_stats.std_dev,
                )
            )
            continue
        scores.append(
            SpringQualityScore(
                pool_id=pool.pool_id,
                z_mineral_ppm=row.z_mineral_ppm,
                z_temp_delta_c=row.z_temp_delta_c,
                z_occupancy_ratio=row.z_occupancy_ratio,
                # The primary 泉质分 is the whole-batch mineral-ppm z score.
                mineral_quality_score=row.z_mineral_ppm,
                valid_mask=True,
                stats_count=ppm_stats.count,
                stats_mean_ppm=ppm_stats.mean,
                stats_std_ppm=ppm_stats.std_dev,
            )
        )
    return tuple(scores)


def _fingerprint(
    context: BatherBookingContext,
    policy: RankingPolicyConfig,
    quality: Sequence[SpringQualityScore],
    final_ids: Sequence[str],
) -> str:
    # Masked/empty filler slots are shielded by the contract and never affect scores or
    # the final list, so the fingerprint covers valid pools only.
    payload = {
        "request_id": context.request_id,
        "config_hash": policy.config_hash,
        "quality": [
            (q.pool_id, round(q.z_mineral_ppm, 12), round(q.z_temp_delta_c, 12),
             round(q.z_occupancy_ratio, 12))
            for q in quality
            if q.valid_mask
        ],
        "final_ids": list(final_ids),
    }
    encoded = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return encoded[:24]


def rank_waitlist(
    context: BatherBookingContext,
    raw_waitlist: Any,
    policy: RankingPolicyConfig,
    normalization: str = NORMALIZATION_WHOLE_BATCH,
    *,
    div_service: SpringDiversityService | None = None,
    rerank_service: RefillTimeRerankService | None = None,
) -> WaitlistRankOutcome:
    """Rank a waitlist entry, invariant to sharding/shuffling/empty slots.

    The waitlist is canonicalized and scored as ONE whole batch. With
    ``normalization='whole_batch'`` the mineral Welford bank is fitted over the
    canonical union (so split partitions share identical global 泉质分); with
    ``'policy_priors'`` the versioned frozen priors are used (identical to the main
    engine path).
    """
    if normalization not in VALID_NORMALIZATIONS:
        raise BookingEntryError(
            "ERR_INVALID_NORMALIZATION",
            f"normalization must be one of {VALID_NORMALIZATIONS}, got {normalization!r}.",
        )

    parsed = parse_waitlist_layout(raw_waitlist)
    pools = parsed.pools

    if normalization == NORMALIZATION_WHOLE_BATCH:
        bank = fit_welford_bank(build_feature_samples(context, pools), priors=None, eps=1e-8)
    else:
        bank = fit_welford_bank((), priors=policy.welford_priors, eps=1e-8)

    quality = compute_quality_scores(context, pools, bank)

    fine_result = score_fine_candidates(
        context=context,
        pools=pools,
        policy=policy,
        welford_bank=bank if normalization == NORMALIZATION_WHOLE_BATCH else None,
    )

    divider = div_service or SpringDiversityService()
    diversity_result = divider.apply_diversity(
        context=context,
        candidates=fine_result.candidates,
        mineral_shares=policy.mineral_shares,
        sliding_window_size=policy.sliding_window_size,
        max_consecutive_same=policy.max_consecutive_same_mineral,
        policy_target_slots=policy.target_slots,
    )

    reranker = rerank_service or RefillTimeRerankService()
    rerank_result = reranker.rerank(
        context=context,
        pools=pools,
        mixed_entries=diversity_result.entries,
        policy=policy,
        use_cache=False,
    )

    final_ids = tuple(slot.pool_id for slot in rerank_result.ranked_slate)
    fingerprint = _fingerprint(context, policy, quality, final_ids)
    return WaitlistRankOutcome(
        request_id=context.request_id,
        config_hash=policy.config_hash,
        policy_version=policy.version,
        normalization=normalization,
        layout=parsed.layout,
        quality_scores=quality,
        fine_result=fine_result,
        diversity_result=diversity_result,
        rerank_result=rerank_result,
        final_pool_ids=final_ids,
        invariant_fingerprint=fingerprint,
        rejected_pools=parsed.rejected,
    )


class WaitlistEntryService:
    """Public reservation-entry facade for split waitlist batches."""

    def __init__(
        self,
        div_service: SpringDiversityService | None = None,
        rerank_service: RefillTimeRerankService | None = None,
    ) -> None:
        self.div_service = div_service or SpringDiversityService()
        self.rerank_service = rerank_service or RefillTimeRerankService()

    def rank(
        self,
        context: BatherBookingContext,
        raw_waitlist: Any,
        policy: RankingPolicyConfig,
        normalization: str = NORMALIZATION_WHOLE_BATCH,
    ) -> WaitlistRankOutcome:
        return rank_waitlist(
            context=context,
            raw_waitlist=raw_waitlist,
            policy=policy,
            normalization=normalization,
            div_service=self.div_service,
            rerank_service=self.rerank_service,
        )

    def rank_batch(
        self,
        context: BatherBookingContext,
        batch_layouts: Sequence[Any],
        policy: RankingPolicyConfig,
        normalization: str = NORMALIZATION_WHOLE_BATCH,
    ) -> WaitlistRankOutcome:
        """Rank an explicit list of waitlist shards."""
        return self.rank(context, list(batch_layouts), policy, normalization=normalization)

    def parse_layout(self, raw_waitlist: Any) -> ParsedWaitlist:
        return parse_waitlist_layout(raw_waitlist)


#: Short alias matching batch-entry vocabulary.
rank_waitlist_batch = rank_waitlist
