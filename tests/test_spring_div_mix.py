"""Unit tests for spring_div_mix Hamilton quota conservation and sliding-window diversity."""

from __future__ import annotations

import unittest

from hotspring_pool_rank.soak_fine_score.contracts import FineRankCandidate
from hotspring_pool_rank.spring_div_mix import (
    DiversityMixError,
    SpringDiversityService,
    allocate_mineral_quotas,
    mix_mineral_diversity,
)
from hotspring_pool_rank.bather_ctx_in.contracts import BatherBookingContext
from datetime import datetime, timezone


def _cand(pool_id: str, mineral: str, logit: float) -> FineRankCandidate:
    return FineRankCandidate(
        pool_id=pool_id,
        pool_name=f"Pool-{pool_id}",
        mineral_type=mineral,
        water_temp_c=40.0,
        occupancy_ratio=0.4,
        raw_logit=logit,
        calibrated_prob=0.1,
        calibrated_prob_decimal="0.10000000",
        mineral_match_score=0.5,
        temp_fit_score=1.0,
        crowd_comfort_score=0.8,
        valid_mask=True,
    )


class TestSpringDiversityMix(unittest.TestCase):
    def test_hamilton_largest_remainder_conserves_exact_target_slots(self) -> None:
        shares = {"sulfur": 0.29, "bicarbonate": 0.28, "radon": 0.22, "saline": 0.21}
        for target in (1, 3, 5, 7, 10, 13):
            alloc = allocate_mineral_quotas(target, shares)
            self.assertEqual(sum(alloc.quotas.values()), target)
            self.assertEqual(alloc.total_allocated, target)

    def test_hamilton_breaks_exact_remainder_ties_deterministically(self) -> None:
        shares = {"sulfur": 0.25, "bicarbonate": 0.25, "radon": 0.25, "saline": 0.25}
        alloc = allocate_mineral_quotas(5, shares)
        self.assertEqual(sum(alloc.quotas.values()), 5)
        # Lexicographical tie-break awards the extra slot to "bicarbonate".
        self.assertEqual(alloc.quotas["bicarbonate"], 2)

    def test_sliding_window_prevents_consecutive_same_mineral_streaks(self) -> None:
        # Top 4 raw logits are all sulfur, which would naively create a 4-in-a-row streak.
        candidates = [
            _cand("S-1", "sulfur", 9.0),
            _cand("S-2", "sulfur", 8.8),
            _cand("S-3", "sulfur", 8.6),
            _cand("S-4", "sulfur", 8.4),
            _cand("B-1", "bicarbonate", 6.5),
            _cand("R-1", "radon", 6.2),
            _cand("SA-1", "saline", 5.9),
        ]
        shares = {"sulfur": 0.4, "bicarbonate": 0.2, "radon": 0.2, "saline": 0.2}
        res = mix_mineral_diversity("REQ-DIV", candidates, target_slots=6, mineral_shares=shares)
        self.assertEqual(res.consecutive_violations, 0)
        minerals = [e.mineral_type for e in res.entries]
        for i in range(1, len(minerals)):
            self.assertNotEqual(minerals[i], minerals[i - 1])

    def test_service_uses_request_target_slots_and_respects_quotas(self) -> None:
        ctx = BatherBookingContext(
            request_id="REQ-SVC",
            guest_id="G-1",
            query_text="温泉",
            mineral_preference="sulfur",
            temp_min_c=38.0,
            temp_max_c=42.0,
            crowd_tolerance=0.6,
            booking_utc=datetime(2026, 12, 6, 8, 30, tzinfo=timezone.utc),
            target_slots=5,
            spa_intent_score=0.9,
        )
        candidates = [
            _cand("S-1", "sulfur", 4.0),
            _cand("B-1", "bicarbonate", 3.8),
            _cand("R-1", "radon", 3.6),
            _cand("SA-1", "saline", 3.4),
            _cand("B-2", "bicarbonate", 3.2),
            _cand("S-2", "sulfur", 3.0),
        ]
        svc = SpringDiversityService()
        res = svc.apply_diversity(ctx, candidates, {"sulfur": 0.3, "bicarbonate": 0.3, "radon": 0.2, "saline": 0.2})
        self.assertEqual(len(res.entries), 5)
        self.assertEqual(res.consecutive_violations, 0)

    def test_homogeneous_pool_list_falls_back_gracefully_with_relax_flag(self) -> None:
        candidates = [_cand("S-1", "sulfur", 5.0), _cand("S-2", "sulfur", 4.0)]
        res = mix_mineral_diversity("REQ-HOMO", candidates, 2, {"sulfur": 1.0})
        self.assertEqual(len(res.entries), 2)
        self.assertEqual(res.consecutive_violations, 1)
        self.assertTrue(res.entries[1].window_relaxed)

    def test_rejects_negative_or_zero_sum_shares(self) -> None:
        with self.assertRaises(DiversityMixError) as cm1:
            allocate_mineral_quotas(5, {"sulfur": -0.1, "radon": 1.1})
        self.assertEqual(cm1.exception.error_code, "ERR_INVALID_SHARE")
        with self.assertRaises(DiversityMixError) as cm2:
            allocate_mineral_quotas(5, {"sulfur": 0.0, "radon": 0.0})
        self.assertEqual(cm2.exception.error_code, "ERR_ZERO_SHARE_SUM")


if __name__ == "__main__":
    unittest.main()
