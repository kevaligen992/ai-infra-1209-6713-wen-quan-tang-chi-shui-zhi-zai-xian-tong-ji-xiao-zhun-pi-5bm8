"""Unit tests for soak_fine_score shifted LogSumExp, OOD rejection, and batch invariance."""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timezone
from decimal import Decimal

from hotspring_pool_rank.bather_ctx_in.contracts import BatherBookingContext, PoolCandidate
from hotspring_pool_rank.soak_fine_score import FineScoringError, SoakFineScoreService, score_fine_candidates
from hotspring_pool_rank.soak_fine_score.energy_calibrator import (
    fit_temperature_calibration,
    shifted_logsumexp,
)
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig


def _make_policy(config_hash: str = "cfg-hash-v1", temperature: float = 1.25) -> RankingPolicyConfig:
    return RankingPolicyConfig(
        version=1,
        policy_tag="test-v1",
        config_hash=config_hash,
        weights={
            "base_logit": 1.0,
            "mineral_match": 1.35,
            "temp_fit": 0.95,
            "crowd_comfort": 0.85,
            "ppm_z_weight": 0.45,
        },
        temperature=temperature,
        ood_energy_threshold=-0.35,
        min_spa_intent_score=0.25,
        decimal_quantum="0.00000001",
        sliding_window_size=2,
        max_consecutive_same_mineral=1,
        target_slots=4,
        mineral_shares={"sulfur": 0.25, "bicarbonate": 0.25, "radon": 0.25, "saline": 0.25},
        decay_half_life_hours=6.0,
        freshness_blend_alpha=0.35,
        max_stale_hours=36.0,
        welford_priors={
            "mineral_ppm": {"count": 100, "mean": 2000.0, "m2": 40000000.0},
            "temp_delta_c": {"count": 100, "mean": 1.0, "m2": 100.0},
            "occupancy_ratio": {"count": 100, "mean": 0.5, "m2": 5.0},
        },
    )


def _make_ctx(request_id: str = "REQ-1", spa_intent: float = 0.85) -> BatherBookingContext:
    return BatherBookingContext(
        request_id=request_id,
        guest_id="G-1",
        query_text="硫磺温泉康养" if spa_intent > 0.2 else "ski arcade",
        mineral_preference="sulfur",
        temp_min_c=38.5,
        temp_max_c=42.0,
        crowd_tolerance=0.65,
        booking_utc=datetime(2026, 12, 6, 8, 30, tzinfo=timezone.utc),
        target_slots=4,
        spa_intent_score=spa_intent,
    )


def _make_pool(pool_id: str, mineral: str, logit: float, valid_mask: bool = True) -> PoolCandidate:
    return PoolCandidate(
        pool_id=pool_id,
        pool_name=f"池-{pool_id}",
        mineral_type=mineral,
        mineral_ppm=2200.0,
        water_temp_c=40.5,
        occupancy_ratio=0.35,
        capacity=20,
        base_logit=logit,
        latest_refill_utc=datetime(2026, 12, 6, 7, 30, tzinfo=timezone.utc),
        valid_mask=valid_mask,
    )


class TestSoakFineScore(unittest.TestCase):
    def test_extreme_logits_plus_minus_500_stay_finite_and_sum_to_decimal_unity(self) -> None:
        lse = shifted_logsumexp([520.0, -540.0, 519.0])
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 520.0 + math.log(1.0 + math.exp(-1.0)), places=9)

        pools = [
            _make_pool("P-HI", "sulfur", 520.0),
            _make_pool("P-LO", "bicarbonate", -540.0),
            _make_pool("P-MID", "radon", 518.5),
        ]
        res = score_fine_candidates(_make_ctx(), pools, _make_policy())
        self.assertFalse(res.ood_rejected)
        self.assertEqual(Decimal(res.decimal_prob_sum), Decimal("1.00000000"))
        for cand in res.candidates:
            self.assertTrue(math.isfinite(cand.raw_logit))
            self.assertTrue(math.isfinite(cand.calibrated_prob))

    def test_helmholtz_energy_rejects_non_spa_ood_query(self) -> None:
        pools = [_make_pool("P-1", "sulfur", 2.1), _make_pool("P-2", "radon", 1.8)]
        res = score_fine_candidates(_make_ctx("REQ-OOD", spa_intent=0.0), pools, _make_policy())
        self.assertTrue(res.ood_rejected)
        self.assertEqual(res.ood_reason, "OOD_NON_SPA_REJECTED")

    def test_temperature_scaling_reduces_expected_calibration_error(self) -> None:
        # Overconfident logits with temperature=1.0 vs calibrated temperature > 1.0
        logits_rows = [
            [4.5, 0.2, -0.5],
            [4.2, 0.5, -0.3],
            [3.8, 0.9, 0.1],
            [0.8, 3.6, 0.2],
            [3.9, 0.4, 0.1],
            [0.3, 0.2, 4.1],
        ]
        labels = [0, 1, 0, 1, 0, 0]
        metrics = fit_temperature_calibration(logits_rows, labels)
        self.assertGreater(metrics.temperature, 1.0)
        self.assertLess(metrics.ece_after, metrics.ece_before)
        self.assertLess(metrics.nll_after, metrics.nll_before)

    def test_batch_invariance_between_single_and_padded_batch(self) -> None:
        policy = _make_policy()
        svc = SoakFineScoreService()
        ctx_target = _make_ctx("REQ-TARGET", spa_intent=0.9)
        target_pools = [_make_pool("P-A", "sulfur", 2.3), _make_pool("P-B", "radon", 1.9)]
        padded_pools = target_pools + [_make_pool("P-PAD", "saline", 999.0, valid_mask=False)]

        single_res = svc.score_single(ctx_target, target_pools, policy, use_cache=False)
        batch_res = svc.score_batch(
            [
                (ctx_target, padded_pools),
                (_make_ctx("REQ-OTHER", spa_intent=0.8), [_make_pool("P-C", "bicarbonate", 1.1)]),
            ],
            policy,
        )
        first = batch_res[0]
        self.assertAlmostEqual(single_res.helmholtz_energy, first.helmholtz_energy, places=9)
        s_map = {c.pool_id: c for c in single_res.candidates}
        b_map = {c.pool_id: c for c in first.candidates if c.valid_mask}
        self.assertEqual(set(s_map.keys()), set(b_map.keys()))
        for pid in s_map:
            self.assertAlmostEqual(s_map[pid].raw_logit, b_map[pid].raw_logit, places=9)
            self.assertAlmostEqual(s_map[pid].calibrated_prob, b_map[pid].calibrated_prob, places=9)

    def test_config_hash_change_invalidates_score_cache(self) -> None:
        svc = SoakFineScoreService()
        ctx = _make_ctx()
        pools = [_make_pool("P-1", "sulfur", 2.0), _make_pool("P-2", "radon", 1.5)]
        p1 = _make_policy(config_hash="hash-rev-1")
        p2 = _make_policy(config_hash="hash-rev-2")

        r1 = svc.score_single(ctx, pools, p1, use_cache=True)
        r1_cached = svc.score_single(ctx, pools, p1, use_cache=True)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r1_cached.cache_hit)

        svc.invalidate_on_config_change("hash-rev-2", 2)
        r2 = svc.score_single(ctx, pools, p2, use_cache=True)
        self.assertFalse(r2.cache_hit)
        self.assertEqual(r2.config_hash, "hash-rev-2")
        self.assertEqual(svc.invalidation_count, 1)

    def test_empty_pool_slate_raises_structured_error(self) -> None:
        with self.assertRaises(FineScoringError) as cm:
            score_fine_candidates(_make_ctx(), [], _make_policy())
        self.assertEqual(cm.exception.error_code, "ERR_EMPTY_POOL_SLATE")


if __name__ == "__main__":
    unittest.main()
