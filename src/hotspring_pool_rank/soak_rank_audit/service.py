"""Public service facade for config-hash-bound audit archiving and atomic export."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

from hotspring_pool_rank.core import SpringWalStore, atomic_write_json, utc_now_iso
from hotspring_pool_rank.refill_time_rerank.contracts import FreshnessRerankResult
from hotspring_pool_rank.soak_fine_score.contracts import FineScoringResult
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig
from hotspring_pool_rank.spring_div_mix.contracts import DiversityMixResult

from .contracts import AuditArchiveError, AuditHealthSummary, SlateAuditBundle
from .slate_archiver import assemble_audit_bundle, compute_health_summary, payload_sha256

#: Upper bound on cached audit query pages so a 10k-booking burst cannot grow heap unbounded.
DEFAULT_QUERY_CACHE_MAX_ENTRIES = 64


def build_slate_audit_bundle(
    policy: RankingPolicyConfig,
    fine_result: FineScoringResult,
    diversity_result: DiversityMixResult | None,
    rerank_result: FreshnessRerankResult | None,
    rejected_inputs: Sequence[dict[str, str]] = (),
    booking_utc_str: str = "",
    idempotency_scope: str = "",
) -> SlateAuditBundle:
    """Build a SlateAuditBundle validated against active policy config_hash."""
    return assemble_audit_bundle(
        policy=policy,
        fine_result=fine_result,
        diversity_result=diversity_result,
        rerank_result=rerank_result,
        rejected_inputs=rejected_inputs,
        booking_utc_str=booking_utc_str,
        idempotency_scope=idempotency_scope,
    )


class SoakRankAuditService:
    """Archives ranked pool slates in SQLite WAL and exports atomic JSON snapshots.

    Archival is idempotent by deterministic ``slate_id``: a timeout retry of an already
    issued slate replays the stored original instead of overwriting it.
    """

    def __init__(
        self,
        store: SpringWalStore,
        query_cache_max_entries: int = DEFAULT_QUERY_CACHE_MAX_ENTRIES,
    ) -> None:
        self.store = store
        self._query_cache: "OrderedDict[tuple[str, int, str], list[dict[str, Any]]]" = OrderedDict()
        self._query_cache_max = max(1, int(query_cache_max_entries))
        self._cache_lock = threading.RLock()
        self.active_config_hash: str = ""
        self.invalidation_count: int = 0
        # Counters for idempotent retry observability.
        self.inserted_slate_count: int = 0
        self.replayed_slate_count: int = 0

    def invalidate_on_config_change(self, new_config_hash: str, _new_version: int = 0) -> None:
        """Invalidate cached audit summaries when policy config_hash changes."""
        with self._cache_lock:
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
        idempotency_scope: str = "",
    ) -> SlateAuditBundle:
        """Archive a slate once; on retry return the original archived bundle.

        The deterministic ``slate_id`` binds request, active config hash and booking
        instant (plus an optional operational scope). A repeated call (typical of an
        at-least-once timeout retry) never overwrites the first issued record: the
        stored original payload is reconstructed and returned with
        ``idempotent_replay=True``.
        """
        bundle = assemble_audit_bundle(
            policy=policy,
            fine_result=fine_result,
            diversity_result=diversity_result,
            rerank_result=rerank_result,
            rejected_inputs=rejected_inputs,
            booking_utc_str=booking_utc_str,
            idempotency_scope=idempotency_scope,
        )
        inserted = self.store.save_audit_slate(
            slate_id=bundle.slate_id,
            request_id=bundle.request_id,
            config_hash=bundle.config_hash,
            policy_version=bundle.policy_version,
            status_code=bundle.status_code,
            payload=bundle.to_dict(),
        )
        with self._cache_lock:
            self._query_cache.clear()
            self.active_config_hash = policy.config_hash

        if inserted:
            self.inserted_slate_count += 1
            return bundle

        # Retry path: the original issued row must win. Reconstruct it verbatim.
        original_row = self.store.get_audit_slate(bundle.slate_id)
        self.replayed_slate_count += 1
        if original_row is not None:
            return SlateAuditBundle.from_dict(original_row["payload"], idempotent_replay=True)
        # Defensive fallback (row vanished between calls): keep the freshly assembled one.
        return bundle

    def get_recorded_slate(self, slate_id: str) -> SlateAuditBundle | None:
        """Return the archived original bundle for a slate id, or None."""
        row = self.store.get_audit_slate(slate_id)
        if row is None:
            return None
        return SlateAuditBundle.from_dict(row["payload"])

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
        with self._cache_lock:
            cache_hit = cache_key in self._query_cache
            if cache_hit:
                self._query_cache.move_to_end(cache_key)
                records = self._query_cache[cache_key]
            else:
                records = self.store.list_audit_slates(limit=limit, slate_id=slate_id)
                self._query_cache[cache_key] = records
                self._query_cache.move_to_end(cache_key)
                while len(self._query_cache) > self._query_cache_max:
                    self._query_cache.popitem(last=False)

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
