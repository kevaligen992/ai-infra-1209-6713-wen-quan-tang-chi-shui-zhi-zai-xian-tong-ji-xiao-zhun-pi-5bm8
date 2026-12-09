"""Unit tests for soak_rank_audit slate archiving, cache invalidation, and atomic export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from hotspring_pool_rank.core import SpringWalStore, StorageWriteError
from hotspring_pool_rank.refill_time_rerank.contracts import FreshnessRerankResult, RerankedPoolSlot
from hotspring_pool_rank.soak_fine_score.contracts import FineScoringResult
from hotspring_pool_rank.soak_rank_audit import AuditArchiveError, SoakRankAuditService, build_slate_audit_bundle
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig
from hotspring_pool_rank.spring_div_mix.contracts import DiversityMixResult, QuotaAllocation


def _policy(cfg_hash: str = "audit-hash-1", version: int = 1) -> RankingPolicyConfig:
    return RankingPolicyConfig(
        version=version,
        policy_tag="audit-test",
        config_hash=cfg_hash,
        weights={"base_logit": 1.0, "mineral_match": 1.0, "temp_fit": 1.0, "crowd_comfort": 1.0, "ppm_z_weight": 0.4},
        temperature=1.25,
        ood_energy_threshold=-0.35,
        min_spa_intent_score=0.25,
        decimal_quantum="0.00000001",
        sliding_window_size=2,
        max_consecutive_same_mineral=1,
        target_slots=2,
        mineral_shares={"sulfur": 0.5, "radon": 0.5},
        decay_half_life_hours=6.0,
        freshness_blend_alpha=0.35,
        max_stale_hours=36.0,
        welford_priors={},
    )


def _stage_results(cfg_hash: str = "audit-hash-1", ood: bool = False) -> tuple[FineScoringResult, DiversityMixResult, FreshnessRerankResult]:
    fine = FineScoringResult(
        request_id="REQ-AUD-1",
        config_hash=cfg_hash,
        policy_version=1,
        helmholtz_energy=-4.2 if not ood else 1.5,
        ood_rejected=ood,
        ood_reason="IN_DISTRIBUTION" if not ood else "OOD_NON_SPA_REJECTED",
        decimal_prob_sum="1.00000000",
        cache_hit=False,
        candidates=(),
    )
    div = DiversityMixResult(
        request_id="REQ-AUD-1",
        quota_allocation=QuotaAllocation(2, {"sulfur": 1, "radon": 1}, {"sulfur": 0.0, "radon": 0.0}, 2),
        consecutive_violations=0,
        entries=(),
    )
    rerank = FreshnessRerankResult(
        request_id="REQ-AUD-1",
        config_hash=cfg_hash,
        policy_version=1,
        booking_utc="2026-12-06T08:30:00Z",
        consecutive_mineral_violations=0,
        cache_hit=False,
        ranked_slate=(
            RerankedPoolSlot(1, "P-S1", "硫泉", "sulfur", 0.5, 0.9438, 2.5, 3.49, 0.6),
            RerankedPoolSlot(2, "P-R1", "氡泉", "radon", 1.5, 0.8409, 2.1, 2.98, 0.4),
        ),
        excluded_pools=(),
    )
    return fine, div, rerank


class TestSoakRankAudit(unittest.TestCase):
    def test_records_and_queries_config_hash_bound_slate_bundle(self) -> None:
        store = SpringWalStore(":memory:")
        audit = SoakRankAuditService(store)
        pol = _policy("h-1")
        fine, div, rerank = _stage_results("h-1")
        bundle = audit.record_slate(pol, fine, div, rerank)
        self.assertEqual(bundle.status_code, "RANK_OK")
        self.assertEqual(bundle.config_hash, "h-1")

        q1 = audit.query_slates("h-1", limit=10)
        q2 = audit.query_slates("h-1", limit=10)
        self.assertFalse(q1["cache_hit"])
        self.assertTrue(q2["cache_hit"])
        self.assertEqual(q2["summary"]["total_slates"], 1)
        self.assertEqual(q2["summary"]["zero_streak_rate"], 1.0)
        store.close()

    def test_rejects_mismatched_stage_config_hash(self) -> None:
        pol = _policy("h-active")
        fine, div, rerank = _stage_results("h-stale")
        with self.assertRaises(AuditArchiveError) as cm:
            build_slate_audit_bundle(pol, fine, div, rerank)
        self.assertEqual(cm.exception.error_code, "ERR_CONFIG_HASH_MISMATCH")

    def test_config_hash_invalidation_clears_audit_query_cache(self) -> None:
        store = SpringWalStore(":memory:")
        audit = SoakRankAuditService(store)
        pol = _policy("h-1")
        fine, div, rerank = _stage_results("h-1")
        audit.record_slate(pol, fine, div, rerank)
        _ = audit.query_slates("h-1", limit=10)
        audit.invalidate_on_config_change("h-2", 2)
        q_after = audit.query_slates("h-2", limit=10)
        self.assertFalse(q_after["cache_hit"])
        self.assertEqual(audit.invalidation_count, 1)
        store.close()

    def test_atomic_json_export_writes_valid_digest_without_leftover_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SpringWalStore(Path(tmp) / "audit.sqlite3")
            audit = SoakRankAuditService(store)
            pol = _policy("h-export")
            fine, div, rerank = _stage_results("h-export")
            audit.record_slate(pol, fine, div, rerank)

            export_file = Path(tmp) / "exports" / "slate_archive.json"
            receipt = audit.export_audit_json(export_file, active_config_hash="h-export", limit=10)
            self.assertTrue(receipt["exported"])
            self.assertTrue(export_file.is_file())
            loaded = json.loads(export_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["integrity_sha256"], receipt["integrity_sha256"])
            tmp_leftovers = list(export_file.parent.glob("*.tmp"))
            self.assertEqual(tmp_leftovers, [])
            store.close()

    def test_atomic_export_to_unwritable_blocker_path_raises_storage_write_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "blocker_file"
            blocker.write_text("file not dir", encoding="utf-8")
            store = SpringWalStore(":memory:")
            audit = SoakRankAuditService(store)
            with self.assertRaises(StorageWriteError) as cm:
                audit.export_audit_json(blocker / "sub" / "export.json", active_config_hash="h-1")
            self.assertEqual(cm.exception.error_code, "ERR_ATOMIC_EXPORT_FAILED")
            store.close()

    def test_records_ood_rejected_slate_and_validates_query_limit(self) -> None:
        store = SpringWalStore(":memory:")
        audit = SoakRankAuditService(store)
        pol = _policy("h-ood")
        fine, _, _ = _stage_results("h-ood", ood=True)
        bundle = audit.record_slate(pol, fine, None, None, booking_utc_str="2026-12-06T08:30:00Z")
        self.assertEqual(bundle.status_code, "OOD_REJECTED")
        res = audit.query_slates("h-ood", limit=10)
        self.assertEqual(res["summary"]["ood_rejected_count"], 1)
        with self.assertRaises(AuditArchiveError) as cm:
            audit.query_slates("h-ood", limit=0)
        self.assertEqual(cm.exception.error_code, "ERR_INVALID_AUDIT_LIMIT")
        store.close()


if __name__ == "__main__":
    unittest.main()
