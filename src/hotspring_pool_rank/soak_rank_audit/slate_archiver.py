"""Bundle assembly, integrity checksum verification, and atomic archive export."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from hotspring_pool_rank.core import utc_now_iso
from hotspring_pool_rank.refill_time_rerank.contracts import FreshnessRerankResult
from hotspring_pool_rank.soak_fine_score.contracts import FineScoringResult
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig
from hotspring_pool_rank.spring_div_mix.contracts import DiversityMixResult

from .contracts import AuditArchiveError, AuditHealthSummary, SlateAuditBundle


def compute_slate_id(
    request_id: str,
    config_hash: str,
    booking_utc: str,
    idempotency_scope: str = "",
) -> str:
    """Derive deterministic slate identifier bound to request, config_hash, and booking time.

    ``idempotency_scope`` distinguishes operational overlays (e.g. a closure-adjusted
    reroute) from the normal slate of the same request without weakening retry dedup
    within one scope.
    """
    raw = f"{request_id}|{config_hash}|{booking_utc}"
    if idempotency_scope:
        raw = f"{raw}|scope={idempotency_scope}"
    return "SLATE-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16].upper()


def assemble_audit_bundle(
    policy: RankingPolicyConfig,
    fine_result: FineScoringResult,
    diversity_result: DiversityMixResult | None,
    rerank_result: FreshnessRerankResult | None,
    rejected_inputs: Sequence[dict[str, str]] = (),
    booking_utc_str: str = "",
    idempotency_scope: str = "",
) -> SlateAuditBundle:
    """Assemble a config-hash-bound SlateAuditBundle from pipeline stage outputs."""
    if fine_result.config_hash != policy.config_hash:
        raise AuditArchiveError(
            "ERR_CONFIG_HASH_MISMATCH",
            f"Fine-score hash {fine_result.config_hash} != active policy hash {policy.config_hash}.",
        )
    if rerank_result is not None and rerank_result.config_hash != policy.config_hash:
        raise AuditArchiveError(
            "ERR_CONFIG_HASH_MISMATCH",
            f"Rerank hash {rerank_result.config_hash} != active policy hash {policy.config_hash}.",
        )

    if fine_result.ood_rejected:
        status_code = "OOD_REJECTED"
        ranked_dicts: tuple[dict[str, Any], ...] = ()
        excluded_dicts: tuple[dict[str, Any], ...] = ()
        violations = 0
        quota_dict: dict[str, Any] = {}
        b_utc = booking_utc_str or utc_now_iso()
    else:
        assert diversity_result is not None and rerank_result is not None
        ranked_dicts = tuple(s.to_dict() for s in rerank_result.ranked_slate)
        excluded_dicts = tuple(e.to_dict() for e in rerank_result.excluded_pools)
        violations = rerank_result.consecutive_mineral_violations
        quota_dict = diversity_result.quota_allocation.to_dict()
        status_code = "RANK_OK" if ranked_dicts else "NO_AVAILABLE_POOLS"
        b_utc = rerank_result.booking_utc

    slate_id = compute_slate_id(fine_result.request_id, policy.config_hash, b_utc, idempotency_scope)
    return SlateAuditBundle(
        slate_id=slate_id,
        request_id=fine_result.request_id,
        config_hash=policy.config_hash,
        policy_version=policy.version,
        status_code=status_code,
        ood_reason=fine_result.ood_reason,
        helmholtz_energy=fine_result.helmholtz_energy,
        decimal_prob_sum=fine_result.decimal_prob_sum,
        consecutive_mineral_violations=violations,
        quota_allocation=quota_dict,
        ranked_slate=ranked_dicts,
        excluded_pools=excluded_dicts,
        rejected_inputs=tuple(dict(r) for r in rejected_inputs),
        created_utc=utc_now_iso(),
        storage_mode=policy.storage_mode,
    )


def compute_health_summary(
    records: Sequence[dict[str, Any]],
    active_config_hash: str,
) -> AuditHealthSummary:
    """Aggregate diversity and freshness metrics across persisted audit records."""
    total = len(records)
    if total == 0:
        return AuditHealthSummary(
            total_slates=0,
            ood_rejected_count=0,
            zero_streak_rate=1.0,
            mean_freshness_weight=0.0,
            active_config_hash=active_config_hash,
        )

    ood_count = 0
    zero_streak_hits = 0
    freshness_vals: list[float] = []
    for rec in records:
        payload = rec.get("payload", rec)
        if payload.get("status_code") == "OOD_REJECTED":
            ood_count += 1
        if int(payload.get("consecutive_mineral_violations", 0)) == 0:
            zero_streak_hits += 1
        for slot in payload.get("ranked_slate", []):
            fw = slot.get("freshness_weight")
            if isinstance(fw, (int, float)):
                freshness_vals.append(float(fw))

    mean_fresh = sum(freshness_vals) / len(freshness_vals) if freshness_vals else 0.0
    return AuditHealthSummary(
        total_slates=total,
        ood_rejected_count=ood_count,
        zero_streak_rate=zero_streak_hits / total,
        mean_freshness_weight=mean_fresh,
        active_config_hash=active_config_hash,
    )


def payload_sha256(data: Any) -> str:
    """Compute SHA-256 digest of exported audit JSON payload."""
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
