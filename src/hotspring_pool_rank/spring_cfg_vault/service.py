"""Public service facade for versioned policy publish, rollback, and cache invalidation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from hotspring_pool_rank.core import PolicyHeadRecord, SpringWalStore

from .contracts import PolicyValidationError, RankingPolicyConfig, VaultMutationReceipt
from .policy_registry import (
    load_json_config_file,
    materialize_policy_config,
    merge_and_validate_policy_payload,
)

DEFAULT_TRACKED_STAGES: tuple[str, ...] = (
    "soak_fine_score",
    "refill_time_rerank",
    "soak_rank_audit",
)


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "configs"


def load_default_policy_bundle(
    policy_path: str | Path | None = None,
    schedule_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and merge default ranking policy and cleaning schedule JSON files."""
    cfg_dir = _default_config_dir()
    p_path = Path(policy_path) if policy_path else cfg_dir / "mineral_ranking_policy.json"
    s_path = Path(schedule_path) if schedule_path else cfg_dir / "cleaning_schedule_rules.json"
    policy_raw = load_json_config_file(p_path)
    schedule_raw = load_json_config_file(s_path)
    combined = dict(policy_raw)
    combined["cleaning_windows"] = schedule_raw.get("standard_cleaning_windows", [])
    return merge_and_validate_policy_payload(combined)


class SpringConfigVaultService:
    """Manages active policy revisions, optimistic locking, and config_hash propagation."""

    def __init__(
        self,
        store: SpringWalStore,
        policy_path: str | Path | None = None,
        schedule_path: str | Path | None = None,
    ) -> None:
        self.store = store
        self._stage_invalidators: dict[str, Callable[[str, int], None]] = {}
        self.invalidation_events: list[dict[str, Any]] = []
        self.store.register_invalidation_hook(self._on_store_invalidation)

        if self.store.get_active_policy() is None:
            initial = load_default_policy_bundle(policy_path=policy_path, schedule_path=schedule_path)
            self.store.seed_initial_policy(initial, policy_tag=str(initial["policy_tag"]))

    def register_stage_invalidator(self, stage_name: str, callback: Callable[[str, int], None]) -> None:
        """Register a downstream module invalidation callback for config_hash updates."""
        self._stage_invalidators[stage_name] = callback

    def _on_store_invalidation(self, new_config_hash: str, new_version: int) -> None:
        for stage_name, callback in self._stage_invalidators.items():
            callback(new_config_hash, new_version)
        self.invalidation_events.append(
            {
                "config_hash": new_config_hash,
                "version": new_version,
                "notified_stages": sorted(self._stage_invalidators.keys()),
            }
        )

    def _to_config(self, record: PolicyHeadRecord) -> RankingPolicyConfig:
        return materialize_policy_config(
            version=record.version,
            policy_tag=record.policy_tag,
            config_hash=record.config_hash,
            payload=record.payload,
            storage_mode=record.storage_mode,
        )

    def get_active_config(self) -> RankingPolicyConfig:
        record = self.store.get_active_policy()
        if record is None:
            raise PolicyValidationError("ERR_POLICY_NOT_INITIALIZED", "No active policy found in vault.")
        return self._to_config(record)

    def publish_policy(
        self,
        expected_version: int,
        policy_patch: dict[str, Any],
        policy_tag: str | None = None,
    ) -> VaultMutationReceipt:
        """Validate policy patch against current active policy and atomically publish."""
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 0:
            raise PolicyValidationError("ERR_INVALID_EXPECTED_VERSION", "expected_version must be a non-negative integer.")
        current = self.store.get_active_policy()
        if current is None:
            raise PolicyValidationError("ERR_POLICY_NOT_INITIALIZED", "Vault has no seeded baseline policy.")
        validated = merge_and_validate_policy_payload(policy_patch, base_policy=current.payload)
        tag = (policy_tag or validated.get("policy_tag") or f"rev-{expected_version + 1}").strip()
        validated["policy_tag"] = tag
        record = self.store.publish_policy_revision(
            expected_version=expected_version,
            policy_payload=validated,
            policy_tag=tag,
        )
        notified = tuple(sorted(set(DEFAULT_TRACKED_STAGES) | set(self._stage_invalidators.keys())))
        return VaultMutationReceipt(
            action="publish",
            previous_version=current.version,
            active_version=record.version,
            config_hash=record.config_hash,
            policy_tag=record.policy_tag,
            invalidated_stages=notified,
            storage_mode=record.storage_mode,
        )

    def rollback_policy(self, expected_version: int, target_version: int) -> VaultMutationReceipt:
        """Roll back active policy pointer to an archived revision with optimistic locking."""
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 0:
            raise PolicyValidationError("ERR_INVALID_EXPECTED_VERSION", "expected_version must be a non-negative integer.")
        if isinstance(target_version, bool) or not isinstance(target_version, int) or target_version < 1:
            raise PolicyValidationError("ERR_INVALID_TARGET_VERSION", "target_version must be a positive integer.")
        current = self.store.get_active_policy()
        prev_ver = current.version if current else 0
        record = self.store.rollback_policy_revision(
            expected_version=expected_version,
            target_version=target_version,
        )
        notified = tuple(sorted(set(DEFAULT_TRACKED_STAGES) | set(self._stage_invalidators.keys())))
        return VaultMutationReceipt(
            action="rollback",
            previous_version=prev_ver,
            active_version=record.version,
            config_hash=record.config_hash,
            policy_tag=record.policy_tag,
            invalidated_stages=notified,
            storage_mode=record.storage_mode,
        )

    def list_revisions(self) -> list[dict[str, Any]]:
        return self.store.list_policy_revisions()
