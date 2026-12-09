"""Public service facade for cleaning-window filtering and refill freshness reranking."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any, Sequence

from hotspring_pool_rank.bather_ctx_in.contracts import BatherBookingContext, PoolCandidate
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig
from hotspring_pool_rank.spring_div_mix.contracts import MixedPoolEntry

from .contracts import ExcludedPoolRecord, FreshnessRerankResult, RerankedPoolSlot
from .freshness_window import (
    check_pool_cleaning_closure,
    compute_exponential_freshness,
    enforce_non_consecutive_minerals,
)

DEFAULT_RERANK_CACHE_MAX_ENTRIES = 512


def _pools_closure_fingerprint(pools: Sequence[PoolCandidate]) -> list[dict[str, Any]]:
    """Compact fingerprint of closure-relevant pool state (local drain windows + refill).

    The cache key must move when pool-local cleaning windows change even if the ranked
    entries and context are identical, otherwise a stale rerank could keep a closed pool
    in the cached slate.
    """
    return [
        {
            "pool_id": p.pool_id,
            "latest_refill_utc": p.latest_refill_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "drain_windows": [
                [
                    w.drain_start_utc.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    w.refill_end_utc.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    w.reason,
                ]
                for w in p.drain_windows
            ],
        }
        for p in sorted(pools, key=lambda item: item.pool_id)
    ]


def rerank_with_refill_freshness(
    context: BatherBookingContext,
    pools: Sequence[PoolCandidate],
    mixed_entries: Sequence[MixedPoolEntry],
    policy: RankingPolicyConfig,
    extra_cleaning_windows: Sequence[dict[str, str]] = (),
) -> FreshnessRerankResult:
    """Filter cleaning closures in [drain_start, refill_end) and apply refill freshness decay.

    ``extra_cleaning_windows`` carries ephemeral operational closures (e.g. a temporary
    pool closure decided by triage) layered on top of the versioned policy windows. It
    does not mutate the policy or its config_hash.
    """
    pool_map = {p.pool_id: p for p in pools}
    excluded: list[ExcludedPoolRecord] = []
    raw_slots: list[RerankedPoolSlot] = []

    # Versioned policy windows plus ephemeral temporary-closure overlays.
    effective_windows: tuple[dict[str, str], ...] = tuple(policy.cleaning_windows) + tuple(
        extra_cleaning_windows or ()
    )

    for entry in mixed_entries:
        pool = pool_map.get(entry.pool_id)
        if pool is None:
            continue
        closure = check_pool_cleaning_closure(
            pool=pool,
            booking_utc=context.booking_utc,
            policy_cleaning_windows=effective_windows,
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

    def __init__(self, cache_max_entries: int = DEFAULT_RERANK_CACHE_MAX_ENTRIES) -> None:
        self._cache: "OrderedDict[tuple[str, str], FreshnessRerankResult]" = OrderedDict()
        self._cache_max = max(1, int(cache_max_entries))
        self._cache_lock = threading.RLock()
        self.active_config_hash: str = ""
        self.invalidation_count: int = 0

    def invalidate_on_config_change(self, new_config_hash: str, _new_version: int = 0) -> None:
        """Purge cached rerank slates whenever policy or cleaning windows change."""
        with self._cache_lock:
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
        extra_cleaning_windows: Sequence[dict[str, str]] = (),
    ) -> FreshnessRerankResult:
        if self.active_config_hash and self.active_config_hash != policy.config_hash:
            self.invalidate_on_config_change(policy.config_hash, policy.version)
        elif not self.active_config_hash:
            self.active_config_hash = policy.config_hash

        sig_payload = {
            "ctx": context.to_dict(),
            "entries": [e.to_dict() for e in mixed_entries],
            "extra_windows": list(extra_cleaning_windows or ()),
            "pool_closures": _pools_closure_fingerprint(pools),
        }
        sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
        key = (policy.config_hash, sig)
        overlay_provided = bool(extra_cleaning_windows)
        if use_cache and not overlay_provided:
            with self._cache_lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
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
            extra_cleaning_windows=extra_cleaning_windows,
        )
        if use_cache and not overlay_provided:
            with self._cache_lock:
                self._cache[key] = result
                self._cache.move_to_end(key)
                while len(self._cache) > self._cache_max:
                    self._cache.popitem(last=False)
        return result
