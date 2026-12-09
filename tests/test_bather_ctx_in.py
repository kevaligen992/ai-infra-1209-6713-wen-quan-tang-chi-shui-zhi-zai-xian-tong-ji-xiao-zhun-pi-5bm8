"""Unit tests for bather_ctx_in guest context ingestion and validation."""

from __future__ import annotations

import unittest
from datetime import timezone

from hotspring_pool_rank.bather_ctx_in import (
    BatherContextService,
    BatherInputError,
    parse_booking_request,
    parse_pool_catalog,
)


class TestBatherContextIngestion(unittest.TestCase):
    def _sample_pool(self, pool_id: str = "POOL-SUL-01", mineral_type: str = "sulfur") -> dict:
        return {
            "pool_id": pool_id,
            "pool_name": "云雾硫泉",
            "mineral_type": mineral_type,
            "mineral_ppm": 2400.0,
            "water_temp_c": 41.0,
            "occupancy_ratio": 0.35,
            "capacity": 20,
            "base_logit": 2.1,
            "latest_refill_utc": "2026-12-06T08:00:00Z",
            "drain_windows": [],
        }

    def test_parses_mixed_offsets_to_utc_and_normalizes_aliases(self) -> None:
        ctx = parse_booking_request(
            {
                "request_id": "REQ-1",
                "guest_id": "G-1",
                "query_text": "周末泡硫磺温泉康养",
                "mineral_preference": "硫磺",
                "temp_min_c": 38.5,
                "temp_max_c": 42.0,
                "crowd_tolerance": 0.6,
                "booking_utc": "2026-12-06T16:30:00+08:00",
                "target_slots": 5,
            }
        )
        self.assertEqual(ctx.mineral_preference, "sulfur")
        self.assertEqual(ctx.booking_utc.tzinfo, timezone.utc)
        self.assertEqual(ctx.booking_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "2026-12-06T08:30:00Z")
        self.assertGreater(ctx.spa_intent_score, 0.5)

    def test_non_spa_query_yields_zero_spa_intent_score(self) -> None:
        ctx = parse_booking_request(
            {
                "request_id": "REQ-OOD",
                "guest_id": "G-2",
                "query_text": "indoor ski lift pass and arcade tokens",
                "mineral_preference": "any",
                "temp_min_c": 38.0,
                "temp_max_c": 41.0,
                "crowd_tolerance": 0.7,
                "booking_utc": "2026-12-06T09:00:00Z",
                "target_slots": 4,
            }
        )
        self.assertEqual(ctx.spa_intent_score, 0.0)

    def test_rejects_inverted_temperature_bounds(self) -> None:
        with self.assertRaises(BatherInputError) as cm:
            parse_booking_request(
                {
                    "request_id": "REQ-BAD-TEMP",
                    "guest_id": "G-3",
                    "query_text": "温泉泡汤",
                    "mineral_preference": "radon",
                    "temp_min_c": 43.0,
                    "temp_max_c": 39.0,
                    "crowd_tolerance": 0.5,
                    "booking_utc": "2026-12-06T09:00:00Z",
                }
            )
        self.assertEqual(cm.exception.error_code, "ERR_INVALID_TEMP_RANGE")

    def test_rejects_naive_timestamp_without_timezone(self) -> None:
        with self.assertRaises(BatherInputError) as cm:
            parse_booking_request(
                {
                    "request_id": "REQ-NAIVE",
                    "guest_id": "G-4",
                    "query_text": "温泉汤池",
                    "mineral_preference": "any",
                    "booking_utc": "2026-12-06T09:00:00",
                }
            )
        self.assertEqual(cm.exception.error_code, "ERR_NAIVE_TIMESTAMP")

    def test_isolates_corrupt_or_duplicate_pools_without_aborting_valid_rows(self) -> None:
        bad_pool = self._sample_pool("POOL-BAD", mineral_type="mercury_toxic")
        dup_pool = self._sample_pool("POOL-SUL-01", mineral_type="sulfur")
        good_pool = self._sample_pool("POOL-SUL-01", mineral_type="sulfur")
        accepted, rejected = parse_pool_catalog([good_pool, bad_pool, dup_pool], allow_partial_rejection=True)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 2)
        self.assertEqual(rejected[0]["error_code"], "ERR_UNKNOWN_MINERAL")
        self.assertEqual(rejected[1]["error_code"], "ERR_DUPLICATE_POOL_ID")

    def test_service_ingest_envelope_rejects_any_as_pool_mineral(self) -> None:
        svc = BatherContextService()
        pool_any = self._sample_pool("POOL-ANY", mineral_type="any")
        with self.assertRaises(BatherInputError) as cm:
            svc.ingest_envelope(
                {
                    "request_id": "REQ-ENV",
                    "guest_id": "G-5",
                    "query_text": "碳酸泉预约",
                    "mineral_preference": "bicarbonate",
                    "booking_utc": "2026-12-06T10:00:00Z",
                },
                [pool_any],
                allow_partial_rejection=False,
            )
        self.assertEqual(cm.exception.error_code, "ERR_INVALID_MINERAL")


if __name__ == "__main__":
    unittest.main()
