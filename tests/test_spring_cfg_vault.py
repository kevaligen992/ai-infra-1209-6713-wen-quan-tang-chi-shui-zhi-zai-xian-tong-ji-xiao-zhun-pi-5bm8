"""Unit tests for spring_cfg_vault WAL optimistic locking, rollback, and invalidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hotspring_pool_rank.core import OptimisticLockError, SpringWalStore
from hotspring_pool_rank.spring_cfg_vault import PolicyValidationError, SpringConfigVaultService


class TestSpringConfigVault(unittest.TestCase):
    def test_wal_store_seeds_baseline_policy_v1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "vault.sqlite3"
            store = SpringWalStore(db_path=db_path)
            vault = SpringConfigVaultService(store=store)
            cfg = vault.get_active_config()
            self.assertEqual(cfg.version, 1)
            self.assertEqual(store.storage_mode, "SQLITE_WAL")
            self.assertEqual(len(cfg.config_hash), 64)
            store.close()

    def test_stale_expected_version_is_rejected_without_overwriting_active_policy(self) -> None:
        store = SpringWalStore(":memory:")
        vault = SpringConfigVaultService(store=store)
        r2 = vault.publish_policy(
            expected_version=1,
            policy_patch={"freshness": {"decay_half_life_hours": 4.0}},
            policy_tag="fast-decay-v2",
        )
        self.assertEqual(r2.active_version, 2)

        with self.assertRaises(OptimisticLockError) as cm:
            vault.publish_policy(
                expected_version=1,
                policy_patch={"freshness": {"decay_half_life_hours": 99.0}},
                policy_tag="stale-overwrite",
            )
        self.assertEqual(cm.exception.error_code, "ERR_STALE_POLICY_VERSION")
        self.assertEqual(cm.exception.current_version, 2)
        self.assertEqual(vault.get_active_config().decay_half_life_hours, 4.0)
        store.close()

    def test_publish_and_rollback_propagate_config_hash_to_registered_stages(self) -> None:
        store = SpringWalStore(":memory:")
        vault = SpringConfigVaultService(store=store)
        seen: dict[str, list[str]] = {"fine": [], "rerank": [], "audit": []}
        vault.register_stage_invalidator("soak_fine_score", lambda h, _v: seen["fine"].append(h))
        vault.register_stage_invalidator("refill_time_rerank", lambda h, _v: seen["rerank"].append(h))
        vault.register_stage_invalidator("soak_rank_audit", lambda h, _v: seen["audit"].append(h))

        v1_hash = vault.get_active_config().config_hash
        pub = vault.publish_policy(
            expected_version=1,
            policy_patch={"calibration": {"temperature": 1.6}},
            policy_tag="temp-1.6",
        )
        self.assertNotEqual(pub.config_hash, v1_hash)
        self.assertEqual(seen["fine"][-1], pub.config_hash)
        self.assertEqual(seen["rerank"][-1], pub.config_hash)
        self.assertEqual(seen["audit"][-1], pub.config_hash)

        rb = vault.rollback_policy(expected_version=2, target_version=1)
        self.assertEqual(rb.active_version, 1)
        self.assertEqual(rb.config_hash, v1_hash)
        self.assertEqual(seen["fine"][-1], v1_hash)
        store.close()

    def test_stage_cache_in_wal_store_rejects_stale_config_hash(self) -> None:
        store = SpringWalStore(":memory:")
        vault = SpringConfigVaultService(store=store)
        h1 = vault.get_active_config().config_hash
        store.put_stage_cache("soak_fine_score", "REQ-1", h1, {"score": 1.23})
        self.assertIsNotNone(store.get_stage_cache("soak_fine_score", "REQ-1", h1))

        pub = vault.publish_policy(
            expected_version=1,
            policy_patch={"weights": {"mineral_match": 1.8}},
            policy_tag="boost-mineral",
        )
        self.assertIsNone(store.get_stage_cache("soak_fine_score", "REQ-1", h1))
        self.assertEqual(store.count_stage_cache("soak_fine_score"), 0)
        self.assertNotEqual(pub.config_hash, h1)
        store.close()

    def test_unwritable_parent_file_triggers_deterministic_memory_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker_file = Path(tmp) / "regular_blocker_file"
            blocker_file.write_text("not a directory", encoding="utf-8")
            bad_db_path = blocker_file / "nested.sqlite3"
            store = SpringWalStore(db_path=bad_db_path)
            vault = SpringConfigVaultService(store=store)
            self.assertEqual(store.storage_mode, "FALLBACK_MEMORY")
            self.assertTrue(bool(store.fallback_reason))
            self.assertEqual(vault.get_active_config().version, 1)
            store.close()

    def test_rejects_invalid_policy_parameters(self) -> None:
        store = SpringWalStore(":memory:")
        vault = SpringConfigVaultService(store=store)
        with self.assertRaises(PolicyValidationError) as cm:
            vault.publish_policy(
                expected_version=1,
                policy_patch={"calibration": {"temperature": -0.5}},
                policy_tag="bad-temp",
            )
        self.assertEqual(cm.exception.error_code, "ERR_INVALID_TEMPERATURE")
        store.close()


if __name__ == "__main__":
    unittest.main()
