"""Temporary pool-closure triage: issue unaffected reservations immediately.

When a pool is closed temporarily at opening time, holding the ENTIRE weekend batch
for manual review delays service. This module evaluates every reservation against the
closure's half-open window and the reservation's own final slate:

* ``ISSUE_NOW``      - the closure does not touch the reservation's issued slate
                       (booking outside the window, or the closed pool was not selected);
                       the normal slate is archived/issued immediately (idempotent).
* ``REROUTED``       - the closed pool was in the slate; the pipeline is re-run with the
                       ephemeral closure overlay and a replacement slate is issued.
* ``HOLD_REVIEW``    - affected and no safe replacement exists; the reservation waits.
* ``INVALID_REQUEST``- the reservation payload failed validation.

Temporary closures are operational overlays; they never mutate or roll back the
versioned policy vault, and post-rollback ranking always resolves the current head.
"""

from __future__ import annotations

import threading
from typing import Any, Sequence

from hotspring_pool_rank.bather_ctx_in.contracts import BatherBookingContext, PoolCandidate
from hotspring_pool_rank.bather_ctx_in.context_parser import parse_utc_timestamp
from hotspring_pool_rank.bather_ctx_in.service import parse_booking_request, parse_pool_catalog
from hotspring_pool_rank.core import utc_now_iso
from hotspring_pool_rank.refill_time_rerank.freshness_window import is_in_half_open_window
from hotspring_pool_rank.refill_time_rerank.service import RefillTimeRerankService
from hotspring_pool_rank.soak_fine_score.service import score_fine_candidates
from hotspring_pool_rank.soak_rank_audit.service import SoakRankAuditService
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig
from hotspring_pool_rank.spring_div_mix.service import SpringDiversityService

from .contracts import (
    DECISION_HOLD_REVIEW,
    DECISION_ISSUE_NOW,
    DECISION_INVALID_REQUEST,
    DECISION_REROUTED,
    ClosureDecision,
    ClosureTriageReport,
    TemporaryClosure,
)


def parse_temporary_closure(raw: dict[str, Any] | TemporaryClosure, closure_id: str | None = None) -> TemporaryClosure:
    """Validate and normalize a temporary closure event to UTC."""
    if isinstance(raw, TemporaryClosure):
        return raw
    if not isinstance(raw, dict):
        raise ValueError("closure must be a JSON object")
    cid = str(raw.get("closure_id") or closure_id or f"TMP-CLOSURE-{utc_now_iso().replace(':', '').replace('-', '')}")
    pool_id = str(raw.get("pool_id", "")).strip()
    if not pool_id:
        from .contracts import BookingEntryError

        raise BookingEntryError("ERR_INVALID_CLOSURE", "Temporary closure requires pool_id.")
    start = parse_utc_timestamp(raw.get("drain_start"), "drain_start")
    end = parse_utc_timestamp(raw.get("refill_end"), "refill_end")
    if end <= start:
        from .contracts import BookingEntryError

        raise BookingEntryError("ERR_EMPTY_CLOSURE_WINDOW", "refill_end must be strictly after drain_start.")
    return TemporaryClosure(
        closure_id=cid,
        pool_id=pool_id,
        drain_start_utc=start,
        refill_end_utc=end,
        reason=str(raw.get("reason", "temporary_closure")),
        created_utc=str(raw.get("created_utc") or utc_now_iso()),
    )


class TemporaryClosureBoard:
    """Thread-safe in-memory board of active temporary closure events."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._closures: dict[str, TemporaryClosure] = {}

    def add(self, raw: dict[str, Any] | TemporaryClosure) -> TemporaryClosure:
        closure = parse_temporary_closure(raw)
        with self._lock:
            self._closures[closure.closure_id] = closure
        return closure

    def remove(self, closure_id: str) -> bool:
        with self._lock:
            return self._closures.pop(closure_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._closures.clear()

    def all(self) -> tuple[TemporaryClosure, ...]:
        with self._lock:
            return tuple(self._closures.values())

    def window_dicts(self) -> tuple[dict[str, str], ...]:
        return tuple(c.window_dict() for c in self.all())


def _coerce_pools(raw_pools: Sequence[Any]) -> tuple[PoolCandidate, ...]:
    if raw_pools and all(isinstance(p, PoolCandidate) for p in raw_pools):
        return tuple(raw_pools)  # type: ignore[return-value]
    pools, _rejected = parse_pool_catalog(list(raw_pools))
    return pools


def _run_pipeline(
    context: BatherBookingContext,
    pools: Sequence[PoolCandidate],
    policy: RankingPolicyConfig,
    extra_windows: Sequence[dict[str, str]] = (),
    *,
    divider: SpringDiversityService,
    reranker: RefillTimeRerankService,
) -> tuple[Any, Any, Any]:
    """Run fine → diversity → freshness in one consistent policy snapshot."""
    fine = score_fine_candidates(context=context, pools=pools, policy=policy)
    if fine.ood_rejected:
        return fine, None, None
    diversity = divider.apply_diversity(
        context=context,
        candidates=fine.candidates,
        mineral_shares=policy.mineral_shares,
        sliding_window_size=policy.sliding_window_size,
        max_consecutive_same=policy.max_consecutive_same_mineral,
        policy_target_slots=policy.target_slots,
    )
    rerank = reranker.rerank(
        context=context,
        pools=pools,
        mixed_entries=diversity.entries,
        policy=policy,
        use_cache=False,
        extra_cleaning_windows=extra_windows,
    )
    return fine, diversity, rerank


def triage_closure_batch(
    closure: dict[str, Any] | TemporaryClosure,
    raw_requests: Sequence[dict[str, Any]],
    raw_pools: Sequence[Any],
    policy: RankingPolicyConfig,
    *,
    mode: str = "classify",
    audit_service: SoakRankAuditService | None = None,
    record_issued: bool = True,
) -> ClosureTriageReport:
    """Classify every reservation against one temporary closure and issue what is safe."""
    if mode not in ("classify", "reroute"):
        from .contracts import BookingEntryError

        raise BookingEntryError("ERR_INVALID_TRIAGE_MODE", "mode must be 'classify' or 'reroute'.")

    event = parse_temporary_closure(closure)
    pools = _coerce_pools(raw_pools)
    divider = SpringDiversityService()
    reranker = RefillTimeRerankService()

    decisions: list[ClosureDecision] = []
    issue_now = 0
    hold = 0
    rerouted = 0
    invalid = 0

    for raw_request in raw_requests:
        try:
            context = parse_booking_request(raw_request)
        except Exception as exc:  # isolate one bad reservation without blocking the batch
            invalid += 1
            decisions.append(
                ClosureDecision(
                    request_id=str(raw_request.get("request_id", "UNKNOWN")) if isinstance(raw_request, dict) else "UNKNOWN",
                    guest_id=str(raw_request.get("guest_id", "")) if isinstance(raw_request, dict) else "",
                    booking_utc="",
                    closure_id=event.closure_id,
                    pool_id=event.pool_id,
                    closure_covers_booking=False,
                    closed_pool_in_current_slate=False,
                    decision=DECISION_INVALID_REQUEST,
                    reason_code="ERR_INVALID_REQUEST",
                    error_code=getattr(exc, "error_code", "ERR_INVALID_REQUEST"),
                    message=str(exc),
                )
            )
            continue

        booking_iso = context.booking_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        covers = is_in_half_open_window(
            context.booking_utc, event.drain_start_utc, event.refill_end_utc
        )

        fine, diversity, rerank = _run_pipeline(context, pools, policy, divider=divider, reranker=reranker)

        # OOD / rejected queries follow the normal terminal archive path and are never
        # blocked by a pool closure (they contain no pool slate).
        if fine.ood_rejected or rerank is None:
            issued_dict = None
            if record_issued and audit_service is not None:
                bundle = audit_service.record_slate(
                    policy=policy,
                    fine_result=fine,
                    diversity_result=None,
                    rerank_result=None,
                    rejected_inputs=(),
                    booking_utc_str=booking_iso,
                )
                issued_dict = bundle.to_dict()
            issue_now += 1
            decisions.append(
                ClosureDecision(
                    request_id=context.request_id,
                    guest_id=context.guest_id,
                    booking_utc=booking_iso,
                    closure_id=event.closure_id,
                    pool_id=event.pool_id,
                    closure_covers_booking=covers,
                    closed_pool_in_current_slate=False,
                    decision=DECISION_ISSUE_NOW,
                    reason_code=f"NORMAL_{fine.ood_reason}",
                    current_slate_ids=(),
                    issued_slate=issued_dict,
                )
            )
            continue

        current_ids = tuple(slot.pool_id for slot in rerank.ranked_slate)
        in_slate = event.pool_id in current_ids

        if not covers:
            reason = "CLOSURE_WINDOW_NOT_COVERING_BOOKING"
        elif not in_slate:
            reason = "CLOSED_POOL_NOT_IN_FINAL_SLATE"
        else:
            reason = "CLOSED_POOL_IN_FINAL_SLATE"

        if not covers or not in_slate:
            issued_dict = None
            if record_issued and audit_service is not None:
                bundle = audit_service.record_slate(
                    policy=policy,
                    fine_result=fine,
                    diversity_result=diversity,
                    rerank_result=rerank,
                    rejected_inputs=(),
                    booking_utc_str=rerank.booking_utc,
                )
                issued_dict = bundle.to_dict()
            issue_now += 1
            decisions.append(
                ClosureDecision(
                    request_id=context.request_id,
                    guest_id=context.guest_id,
                    booking_utc=booking_iso,
                    closure_id=event.closure_id,
                    pool_id=event.pool_id,
                    closure_covers_booking=covers,
                    closed_pool_in_current_slate=in_slate,
                    decision=DECISION_ISSUE_NOW,
                    reason_code=reason,
                    current_slate_ids=current_ids,
                    issued_slate=issued_dict,
                    excluded_pools=tuple(e.to_dict() for e in rerank.excluded_pools),
                )
            )
            continue

        # The closed pool is in the reservation's current issuable slate.
        if mode == "classify":
            hold += 1
            decisions.append(
                ClosureDecision(
                    request_id=context.request_id,
                    guest_id=context.guest_id,
                    booking_utc=booking_iso,
                    closure_id=event.closure_id,
                    pool_id=event.pool_id,
                    closure_covers_booking=True,
                    closed_pool_in_current_slate=True,
                    decision=DECISION_HOLD_REVIEW,
                    reason_code="CLOSED_POOL_IN_SLATE_AWAIT_REVIEW",
                    current_slate_ids=current_ids,
                    excluded_pools=tuple(e.to_dict() for e in rerank.excluded_pools),
                )
            )
            continue

        # reroute mode: recompute with the ephemeral closure overlay.
        overlay_rerank = reranker.rerank(
            context=context,
            pools=pools,
            mixed_entries=diversity.entries,  # type: ignore[union-attr]
            policy=policy,
            use_cache=False,
            extra_cleaning_windows=[event.window_dict()],
        )
        rerouted_ids = tuple(slot.pool_id for slot in overlay_rerank.ranked_slate)
        if not rerouted_ids:
            hold += 1
            decisions.append(
                ClosureDecision(
                    request_id=context.request_id,
                    guest_id=context.guest_id,
                    booking_utc=booking_iso,
                    closure_id=event.closure_id,
                    pool_id=event.pool_id,
                    closure_covers_booking=True,
                    closed_pool_in_current_slate=True,
                    decision=DECISION_HOLD_REVIEW,
                    reason_code="NO_REPLACEMENT_AVAILABLE",
                    current_slate_ids=current_ids,
                    excluded_pools=tuple(e.to_dict() for e in overlay_rerank.excluded_pools),
                )
            )
            continue

        rerouted_dict = None
        if record_issued and audit_service is not None:
            # Distinct idempotency scope for the closure-adjusted slate so a later retry
            # of this triage replays the rerouted original rather than the base slate.
            bundle = audit_service.record_slate(
                policy=policy,
                fine_result=fine,
                diversity_result=diversity,
                rerank_result=overlay_rerank,
                rejected_inputs=(),
                booking_utc_str=overlay_rerank.booking_utc,
                idempotency_scope=f"temp-closure:{event.closure_id}",
            )
            rerouted_dict = bundle.to_dict()
        rerouted += 1
        decisions.append(
            ClosureDecision(
                request_id=context.request_id,
                guest_id=context.guest_id,
                booking_utc=booking_iso,
                closure_id=event.closure_id,
                pool_id=event.pool_id,
                closure_covers_booking=True,
                closed_pool_in_current_slate=True,
                decision=DECISION_REROUTED,
                reason_code="REROUTED_AFTER_TEMP_CLOSURE",
                current_slate_ids=current_ids,
                rerouted_slate=rerouted_dict,
                excluded_pools=tuple(e.to_dict() for e in overlay_rerank.excluded_pools),
            )
        )

    return ClosureTriageReport(
        closure=event.to_dict(),
        config_hash=policy.config_hash,
        policy_version=policy.version,
        mode=mode,
        total_requests=len(raw_requests),
        issue_now_count=issue_now,
        hold_review_count=hold,
        rerouted_count=rerouted,
        invalid_request_count=invalid,
        decisions=tuple(decisions),
        generated_utc=utc_now_iso(),
    )


class ClosureTriageService:
    """Facade combining the temporary-closure board with batch triage."""

    def __init__(self, audit_service: SoakRankAuditService | None = None) -> None:
        self.board = TemporaryClosureBoard()
        self.audit_service = audit_service

    def register_closure(self, raw: dict[str, Any] | TemporaryClosure) -> TemporaryClosure:
        return self.board.add(raw)

    def triage(
        self,
        closure: dict[str, Any] | TemporaryClosure,
        raw_requests: Sequence[dict[str, Any]],
        raw_pools: Sequence[Any],
        policy: RankingPolicyConfig,
        *,
        mode: str = "classify",
        record_issued: bool = True,
        audit_service: SoakRankAuditService | None = None,
    ) -> ClosureTriageReport:
        return triage_closure_batch(
            closure=closure,
            raw_requests=raw_requests,
            raw_pools=raw_pools,
            policy=policy,
            mode=mode,
            audit_service=audit_service or self.audit_service,
            record_issued=record_issued,
        )
