"""Unit tests for refill_time_rerank half-open intervals and freshness decay."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from hotspring_pool_rank.bather_ctx_in.contracts import BatherBookingContext, DrainWindowSpec, PoolCandidate
from hotspring_pool_rank.refill_time_rerank import (
    FreshnessRerankError,
    RefillTimeRerankService,
    rerank_with_refill_freshness,
)
from hotspring_pool_rank.refill_time_rerank.freshness_window import (
    compute_exponential_freshness,
    is_in_half_open_window,
)
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig
from hotspring_pool_rank.spring_div_mix.contracts import MixedPoolEntry


def _policy(config_hash: str = "cfg-rerank-1", windows: tuple[dict[str, str], ...] = ()) -> RankingPolicyConfig:
    return RankingPolicyConfig(
        version=1,
        policy_tag="rerank-test",
        config_hash=config_hash,
        weights={"base_logit": 1.0, "mineral_match": 1.0, "temp_fit": 1.0, "crowd_comfort": 1.0, "ppm_z_weight": 0.4},
        temperature=1.2,
        ood_energy_threshold=-0.3,
        min_spa_intent_score=0.25,
        decimal_quantum="0.00000001",
        sliding_window_size=2,
        max_consecutive_same_mineral=1,
        target_slots=4,
        mineral_shares={"sulfur": 0.25, "bicarbonate": 0.25, "radon": 0.25, "saline": 0.25},
        decay_half_life_hours=6.0,
        freshness_blend_alpha=0.5,
        max_stale_hours=24.0,
        welford_priors={},
        cleaning_windows=windows,
    )


def _ctx(booking_utc: datetime) -> BatherBookingContext:
    return BatherBookingContext(
        request_id="REQ-RR",
        guest_id="G-1",
        query_text="温泉汤池",
        mineral_preference="any",
        temp_min_c=38.0,
        temp_max_c=42.0,
        crowd_tolerance=0.6,
        booking_utc=booking_utc,
        target_slots=4,
        spa_intent_score=0.8,
    )


def _pool(
    pool_id: str,
    mineral: str,
    refill_utc: datetime,
    windows: tuple[DrainWindowSpec, ...] = (),
) -> PoolCandidate:
    return PoolCandidate(
        pool_id=pool_id,
        pool_name=f"Pool-{pool_id}",
        mineral_type=mineral,
        mineral_ppm=2000.0,
        water_temp_c=40.0,
        occupancy_ratio=0.4,
        capacity=20,
        base_logit=2.0,
        latest_refill_utc=refill_utc,
        drain_windows=windows,
    )


def _entry(rank_pos: int, pool_id: str, mineral: str, div_score: float) -> MixedPoolEntry:
    return MixedPoolEntry(
        rank_pos=rank_pos,
        pool_id=pool_id,
        pool_name=f"Pool-{pool_id}",
        mineral_type=mineral,
        raw_logit=div_score,
        calibrated_prob=0.25,
        diversity_adjusted_score=div_score,
        quota_matched=True,
        window_relaxed=False,
    )


class TestRefillTimeRerank(unittest.TestCase):
    def test_half_open_drain_window_excludes_start_and_includes_end(self) -> None:
        start = datetime(2026, 12, 6, 8, 30, tzinfo=timezone.utc)
        end = datetime(2026, 12, 6, 10, 30, tzinfo=timezone.utc)
        self.assertTrue(is_in_half_open_window(start, start, end))
        self.assertFalse(is_in_half_open_window(end, start, end))

        booking = datetime(2026, 12, 6, 8, 30, tzinfo=timezone.utc)
        p_closed = _pool(
            "P-CLOSED",
            "radon",
            datetime(2026, 12, 6, 5, 0, tzinfo=timezone.utc),
            windows=(DrainWindowSpec(start, end, "exact_start"),),
        )
        p_reopened = _pool(
            "P-REOPEN",
            "saline",
            booking,
            windows=(DrainWindowSpec(datetime(2026, 12, 6, 6, 30, tzinfo=timezone.utc), booking, "exact_end"),),
        )
        entries = [_entry(1, "P-CLOSED", "radon", 3.0), _entry(2, "P-REOPEN", "saline", 2.8)]
        res = rerank_with_refill_freshness(_ctx(booking), [p_closed, p_reopened], entries, _policy())
        self.assertEqual([s.pool_id for s in res.ranked_slate], ["P-REOPEN"])
        self.assertEqual(len(res.excluded_pools), 1)
        self.assertEqual(res.excluded_pools[0].pool_id, "P-CLOSED")
        self.assertEqual(res.excluded_pools[0].reason_code, "EXCLUDED_CLEANING_WINDOW")

    def test_mixed_timezone_policy_cleaning_window_matches_utc_instant(self) -> None:
        # 12:00+08:00 == 04:00Z, 14:00+08:00 == 06:00Z
        booking = datetime(2026, 12, 6, 4, 30, tzinfo=timezone.utc)
        pol = _policy(
            windows=(
                {
                    "pool_id": "P-TZ",
                    "drain_start": "2026-12-06T12:00:00+08:00",
                    "refill_end": "2026-12-06T14:00:00+08:00",
                    "reason": "tz_cleaning",
                },
            )
        )
        p_tz = _pool("P-TZ", "bicarbonate", datetime(2026, 12, 6, 2, 0, tzinfo=timezone.utc))
        res = rerank_with_refill_freshness(_ctx(booking), [p_tz], [_entry(1, "P-TZ", "bicarbonate", 3.0)], pol)
        self.assertEqual(len(res.ranked_slate), 0)
        self.assertEqual(res.excluded_pools[0].reason_code, "EXCLUDED_CLEANING_WINDOW")

    def test_exponential_freshness_decay_boosts_recently_refilled_pool(self) -> None:
        booking = datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)
        p_fresh = _pool("P-FRESH", "sulfur", datetime(2026, 12, 6, 9, 45, tzinfo=timezone.utc))
        p_older = _pool("P-OLDER", "bicarbonate", datetime(2026, 12, 5, 22, 0, tzinfo=timezone.utc))
        entries = [_entry(1, "P-OLDER", "bicarbonate", 2.4), _entry(2, "P-FRESH", "sulfur", 2.2)]
        res = rerank_with_refill_freshness(_ctx(booking), [p_fresh, p_older], entries, _policy())
        self.assertEqual(res.ranked_slate[0].pool_id, "P-FRESH")
        self.assertGreater(res.ranked_slate[0].freshness_weight, res.ranked_slate[1].freshness_weight)

    def test_stale_water_exceeding_max_stale_hours_is_excluded(self) -> None:
        booking = datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)
        p_stale = _pool("P-STALE", "sulfur", datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc))
        p_ok = _pool("P-OK", "radon", datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc))
        res = rerank_with_refill_freshness(
            _ctx(booking),
            [p_stale, p_ok],
            [_entry(1, "P-STALE", "sulfur", 3.0), _entry(2, "P-OK", "radon", 2.5)],
            _policy(),
        )
        self.assertEqual([s.pool_id for s in res.ranked_slate], ["P-OK"])
        self.assertEqual(res.excluded_pools[0].reason_code, "EXCLUDED_STALE_WATER")

    def test_config_hash_invalidation_clears_rerank_cache(self) -> None:
        svc = RefillTimeRerankService()
        booking = datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)
        pools = [_pool("P-1", "sulfur", datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc))]
        entries = [_entry(1, "P-1", "sulfur", 2.5)]
        p1 = _policy(config_hash="hash-1")
        p2 = _policy(config_hash="hash-2")

        r1 = svc.rerank(_ctx(booking), pools, entries, p1, use_cache=True)
        r1_hit = svc.rerank(_ctx(booking), pools, entries, p1, use_cache=True)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r1_hit.cache_hit)

        svc.invalidate_on_config_change("hash-2", 2)
        r2 = svc.rerank(_ctx(booking), pools, entries, p2, use_cache=True)
        self.assertFalse(r2.cache_hit)
        self.assertEqual(svc.invalidation_count, 1)

    def test_invalid_half_life_or_empty_window_raises_structured_error(self) -> None:
        now = datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)
        with self.assertRaises(FreshnessRerankError) as cm1:
            compute_exponential_freshness(now, now, decay_half_life_hours=0.0, max_stale_hours=10.0)
        self.assertEqual(cm1.exception.error_code, "ERR_INVALID_HALF_LIFE")

        with self.assertRaises(FreshnessRerankError) as cm2:
            is_in_half_open_window(now, now, now)
        self.assertEqual(cm2.exception.error_code, "ERR_EMPTY_HALF_OPEN_INTERVAL")


if __name__ == "__main__":
    unittest.main()
