"""Public service facade for cleaning-window filtering and refill freshness reranking."""

from __future__ import annotations

import hashlib
import json
from typing import Sequence

from hotspring_pool_rank.bather_ctx_in.contracts import BatherBookingContext, PoolCandidate
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig
from hotspring_pool_rank.spring_div_mix.contracts import MixedPoolEntry

from .contracts import ExcludedPoolRecord, FreshnessRerankResult, RerankedPoolSlot
from .freshness_window import (
    check_pool_cleaning_closure,
    compute_exponential_freshness,
    enforce_non_consecutive_minerals,
)


def rerank_with_refill_freshness(
    context: BatherBookingContext,
    pools: Sequence[PoolCandidate],
    mixed_entries: Sequence[MixedPoolEntry],
    policy: RankingPolicyConfig,
) -> FreshnessRerankResult:
    """Filter cleaning closures in [drain_start, refill_end) and apply refill freshness decay."""
    pool_map = {p.pool_id: p for p in pools}
    excluded: list[ExcludedPoolRecord] = []
    raw_slots: list[RerankedPoolSlot] = []

    for entry in mixed_entries:
        pool = pool_map.get(entry.pool_id)
        if pool is None:
            continue
        closure = check_pool_cleaning_closure(
            pool=pool,
            booking_utc=context.booking_utc,
            policy_cleaning_windows=policy.cleaning_windows,
        )
        if closure is not None:
            excluded.append(closure)
            continue

        hours_since, fresh_w, stale_exceeded = compute_exponential_freshness(
            latest_refill_utc=pool.latest_refill_utc,
            booking_utc=context.booking_utc,
            decay_half_life_hours=policy.decay_half_life_hours,
            max_stale_hours=policy.max_stale_hours,
        )
        if stale_exceeded:
            excluded.append(
                ExcludedPoolRecord(
                    pool_id=pool.pool_id,
                    pool_name=pool.pool_name,
                    mineral_type=pool.mineral_type,
                    reason_code="EXCLUDED_STALE_WATER",
                    detail=f"hours_since_refill={hours_since:.2f} > max_stale_hours={policy.max_stale_hours}",
                )
            )
            continue

        freshness_bonus = policy.freshness_blend_alpha * fresh_w * 3.0
        final_score = entry.diversity_adjusted_score + freshness_bonus
        raw_slots.append(
            RerankedPoolSlot(
                final_rank=0,
                pool_id=pool.pool_id,
                pool_name=pool.pool_name,
                mineral_type=pool.mineral_type,
                hours_since_refill=hours_since,
                freshness_weight=fresh_w,
                diversity_adjusted_score=entry.diversity_adjusted_score,
                final_score=final_score,
                calibrated_prob=entry.calibrated_prob,
            )
        )

    final_slots, violations = enforce_non_consecutive_minerals(raw_slots)
    return FreshnessRerankResult(
        request_id=context.request_id,
        config_hash=policy.config_hash,
        policy_version=policy.version,
        booking_utc=context.booking_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        consecutive_mineral_violations=violations,
        cache_hit=False,
        ranked_slate=final_slots,
        excluded_pools=tuple(excluded),
    )


class RefillTimeRerankService:
    """Config-hash-cached freshness reranker invalidated on policy or window updates."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], FreshnessRerankResult] = {}
        self.active_config_hash: str = ""
        self.invalidation_count: int = 0

    def invalidate_on_config_change(self, new_config_hash: str, _new_version: int = 0) -> None:
        """Purge cached rerank slates whenever policy or cleaning windows change."""
        if new_config_hash != self.active_config_hash:
            self._cache.clear()
            self.active_config_hash = new_config_hash
            self.invalidation_count += 1

    def rerank(
        self,
        context: BatherBookingContext,
        pools: Sequence[PoolCandidate],
        mixed_entries: Sequence[MixedPoolEntry],
        policy: RankingPolicyConfig,
        use_cache: bool = True,
    ) -> FreshnessRerankResult:
        if self.active_config_hash and self.active_config_hash != policy.config_hash:
            self.invalidate_on_config_change(policy.config_hash, policy.version)
        elif not self.active_config_hash:
            self.active_config_hash = policy.config_hash

        sig_payload = {
            "ctx": context.to_dict(),
            "entries": [e.to_dict() for e in mixed_entries],
        }
        sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
        key = (policy.config_hash, sig)
        if use_cache and key in self._cache:
            cached = self._cache[key]
            return FreshnessRerankResult(
                request_id=cached.request_id,
                config_hash=cached.config_hash,
                policy_version=cached.policy_version,
                booking_utc=cached.booking_utc,
                consecutive_mineral_violations=cached.consecutive_mineral_violations,
                cache_hit=True,
                ranked_slate=cached.ranked_slate,
                excluded_pools=cached.excluded_pools,
            )

        result = rerank_with_refill_freshness(
            context=context,
            pools=pools,
            mixed_entries=mixed_entries,
            policy=policy,
        )
        if use_cache:
            self._cache[key] = result
        return result
