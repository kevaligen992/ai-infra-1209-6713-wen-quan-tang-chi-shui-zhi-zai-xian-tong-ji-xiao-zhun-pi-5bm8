"""Unit tests for mineral_welford online normalization and numerical stability."""

from __future__ import annotations

import math
import unittest

from hotspring_pool_rank.mineral_welford import (
    MineralFeatureSample,
    MineralWelfordService,
    WelfordInputError,
    compute_welford_summary,
    normalize_pool_features,
)


class TestMineralWelfordScaler(unittest.TestCase):
    def test_large_constant_offset_avoids_catastrophic_cancellation(self) -> None:
        # Naive E[x^2] - E[x]^2 under float64 degrades or turns negative around 1e8 + tiny delta;
        # Welford centering tracks Decimal precision cleanly.
        samples = [
            MineralFeatureSample(
                pool_id=f"P-{i}",
                mineral_ppm=1e7 + 0.01 * i,
                temp_delta_c=1.0 + 0.1 * i,
                occupancy_ratio=0.4,
            )
            for i in range(1, 6)
        ]
        svc = MineralWelfordService()
        parity = svc.verify_decimal_parity([s.mineral_ppm for s in samples])
        self.assertLess(parity["mean_abs_err"], 1e-9)
        self.assertLess(parity["var_abs_err"], 1e-6)

        summary = compute_welford_summary(samples)
        self.assertGreater(summary["mineral_ppm"].variance, 0.0)
        self.assertFalse(summary["mineral_ppm"].is_constant)

    def test_constant_zero_variance_feature_has_no_div_by_zero(self) -> None:
        samples = [
            MineralFeatureSample(
                pool_id=f"P-CONST-{i}",
                mineral_ppm=100000.01,
                temp_delta_c=0.0,
                occupancy_ratio=0.5,
            )
            for i in range(4)
        ]
        normalized = normalize_pool_features(samples)
        for row in normalized:
            self.assertTrue(math.isfinite(row.z_mineral_ppm))
            self.assertEqual(row.z_mineral_ppm, 0.0)
            self.assertEqual(row.z_temp_delta_c, 0.0)
            self.assertEqual(row.z_occupancy_ratio, 0.0)

    def test_frozen_priors_enforce_strict_batch_invariance(self) -> None:
        priors = {
            "mineral_ppm": {"count": 50, "mean": 2000.0, "m2": 5000000.0},
            "temp_delta_c": {"count": 50, "mean": 1.2, "m2": 32.0},
            "occupancy_ratio": {"count": 50, "mean": 0.45, "m2": 2.0},
        }
        target = MineralFeatureSample("P-TARGET", mineral_ppm=2480.0, temp_delta_c=0.4, occupancy_ratio=0.35)
        padded_dummy = MineralFeatureSample("P-PAD", mineral_ppm=99999.0, temp_delta_c=20.0, occupancy_ratio=1.0, valid_mask=False)
        extra_neighbor = MineralFeatureSample("P-EXTRA", mineral_ppm=1200.0, temp_delta_c=3.0, occupancy_ratio=0.9)

        svc = MineralWelfordService(priors=priors)
        single_out = svc.transform_frozen([target])[0]
        batch_out = svc.transform_frozen([target, padded_dummy, extra_neighbor])

        self.assertAlmostEqual(single_out.z_mineral_ppm, batch_out[0].z_mineral_ppm, places=12)
        self.assertAlmostEqual(single_out.z_temp_delta_c, batch_out[0].z_temp_delta_c, places=12)
        self.assertEqual(batch_out[1].z_mineral_ppm, 0.0)
        self.assertFalse(batch_out[1].valid_mask)

    def test_masked_rows_do_not_pollute_online_fit_statistics(self) -> None:
        valid_only = [
            MineralFeatureSample("P-1", 1500.0, 0.5, 0.3, valid_mask=True),
            MineralFeatureSample("P-2", 2500.0, 1.5, 0.5, valid_mask=True),
        ]
        with_masked = valid_only + [
            MineralFeatureSample("P-MASKED", 90000.0, 50.0, 1.5, valid_mask=False),
        ]
        s1 = compute_welford_summary(valid_only)
        s2 = compute_welford_summary(with_masked)
        self.assertEqual(s1["mineral_ppm"].count, 2)
        self.assertEqual(s2["mineral_ppm"].count, 2)
        self.assertAlmostEqual(s1["mineral_ppm"].mean, s2["mineral_ppm"].mean, places=12)
        self.assertAlmostEqual(s1["mineral_ppm"].variance, s2["mineral_ppm"].variance, places=12)

    def test_rejects_non_finite_feature_values(self) -> None:
        svc = MineralWelfordService()
        with self.assertRaises(WelfordInputError) as cm:
            svc.fit_online([MineralFeatureSample("P-NAN", float("nan"), 1.0, 0.5)])
        self.assertEqual(cm.exception.error_code, "ERR_NON_FINITE_FEATURE")

    def test_rejects_empty_batch_normalization(self) -> None:
        with self.assertRaises(WelfordInputError) as cm:
            normalize_pool_features([])
        self.assertEqual(cm.exception.error_code, "ERR_EMPTY_FEATURE_BATCH")


if __name__ == "__main__":
    unittest.main()
