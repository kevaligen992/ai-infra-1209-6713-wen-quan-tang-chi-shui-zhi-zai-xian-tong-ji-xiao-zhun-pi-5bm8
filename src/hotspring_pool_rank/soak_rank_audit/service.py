"""Public service facade for config-hash-bound audit archiving and atomic export."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from hotspring_pool_rank.core import SpringWalStore, atomic_write_json, utc_now_iso
from hotspring_pool_rank.refill_time_rerank.contracts import FreshnessRerankResult
from hotspring_pool_rank.soak_fine_score.contracts import FineScoringResult
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig
from hotspring_pool_rank.spring_div_mix.contracts import DiversityMixResult

from .contracts import AuditArchiveError, AuditHealthSummary, SlateAuditBundle
from .slate_archiver import assemble_audit_bundle, compute_health_summary, payload_sha256


def build_slate_audit_bundle(
    policy: RankingPolicyConfig,
    fine_result: FineScoringResult,
    diversity_result: DiversityMixResult | None,
    rerank_result: FreshnessRerankResult | None,
    rejected_inputs: Sequence[dict[str, str]] = (),
    booking_utc_str: str = "",
) -> SlateAuditBundle:
    """Build a SlateAuditBundle validated against active policy config_hash."""
    return assemble_audit_bundle(
        policy=policy,
        fine_result=fine_result,
        diversity_result=diversity_result,
        rerank_result=rerank_result,
        rejected_inputs=rejected_inputs,
        booking_utc_str=booking_utc_str,
    )


class SoakRankAuditService:
    """Archives ranked pool slates in SQLite WAL and exports atomic JSON snapshots."""

    def __init__(self, store: SpringWalStore) -> None:
        self.store = store
        self._query_cache: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
        self.active_config_hash: str = ""
        self.invalidation_count: int = 0

    def invalidate_on_config_change(self, new_config_hash: str, _new_version: int = 0) -> None:
        """Invalidate cached audit summaries when policy config_hash changes."""
        if new_config_hash != self.active_config_hash:
            self._query_cache.clear()
            self.active_config_hash = new_config_hash
            self.invalidation_count += 1

    def record_slate(
        self,
        policy: RankingPolicyConfig,
        fine_result: FineScoringResult,
        diversity_result: DiversityMixResult | None,
        rerank_result: FreshnessRerankResult | None,
        rejected_inputs: Sequence[dict[str, str]] = (),
        booking_utc_str: str = "",
    ) -> SlateAuditBundle:
        bundle = assemble_audit_bundle(
            policy=policy,
            fine_result=fine_result,
            diversity_result=diversity_result,
            rerank_result=rerank_result,
            rejected_inputs=rejected_inputs,
            booking_utc_str=booking_utc_str,
        )
        self.store.save_audit_slate(
            slate_id=bundle.slate_id,
            request_id=bundle.request_id,
            config_hash=bundle.config_hash,
            policy_version=bundle.policy_version,
            status_code=bundle.status_code,
            payload=bundle.to_dict(),
        )
        self._query_cache.clear()
        self.active_config_hash = policy.config_hash
        return bundle

    def query_slates(
        self,
        active_config_hash: str,
        limit: int = 20,
        slate_id: str | None = None,
    ) -> dict[str, Any]:
        if limit < 1 or limit > 200:
            raise AuditArchiveError("ERR_INVALID_AUDIT_LIMIT", "limit must be in [1, 200].")
        if self.active_config_hash and self.active_config_hash != active_config_hash:
            self.invalidate_on_config_change(active_config_hash)
        elif not self.active_config_hash:
            self.active_config_hash = active_config_hash

        cache_key = (active_config_hash, int(limit), slate_id or "")
        cache_hit = cache_key in self._query_cache
        if cache_hit:
            records = self._query_cache[cache_key]
        else:
            records = self.store.list_audit_slates(limit=limit, slate_id=slate_id)
            self._query_cache[cache_key] = records

        summary: AuditHealthSummary = compute_health_summary(records, active_config_hash=active_config_hash)
        return {
            "active_config_hash": active_config_hash,
            "cache_hit": cache_hit,
            "summary": summary.to_dict(),
            "records": records,
        }

    def export_audit_json(
        self,
        export_path: str | Path,
        active_config_hash: str,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Atomically export audit slates with SHA-256 verification digest."""
        snapshot = self.query_slates(active_config_hash=active_config_hash, limit=limit)
        export_doc = {
            "exported_utc": utc_now_iso(),
            "active_config_hash": active_config_hash,
            "summary": snapshot["summary"],
            "records": snapshot["records"],
        }
        digest = payload_sha256(export_doc)
        export_doc["integrity_sha256"] = digest
        written_path = atomic_write_json(export_path, export_doc)
        return {
            "exported": True,
            "export_path": str(written_path),
            "record_count": len(snapshot["records"]),
            "integrity_sha256": digest,
        }
