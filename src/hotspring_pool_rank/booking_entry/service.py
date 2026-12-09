"""Unified public facade for the reservation entry layer.

This mirrors the seven subpackage ``service.py`` facades and gives callers one object
covering split-waitlist invariant ranking, streaming weekend scoring, and temporary
closure triage. The engine in :mod:`hotspring_pool_rank.server` delegates here.
"""

from __future__ import annotations

from typing import Any, Sequence

from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig

from .closure_triage import ClosureTriageService, triage_closure_batch
from .streaming_bench import run_weekend_scoring_batch
from .waitlist_batch import WaitlistEntryService, rank_waitlist


class BookingEntryService:
    """One-stop reservation-entry service (waitlist batches, streaming bench, triage)."""

    def __init__(self, audit_service: Any | None = None) -> None:
        self.waitlist = WaitlistEntryService()
        self.triage = ClosureTriageService(audit_service=audit_service)
        self.audit_service = audit_service

    def rank_waitlist(
        self,
        context: Any,
        raw_waitlist: Any,
        policy: RankingPolicyConfig,
        normalization: str = "whole_batch",
    ) -> Any:
        """Rank a split/shuffled/padded waitlist with whole-batch score invariance."""
        return self.waitlist.rank(
            context=context,
            raw_waitlist=raw_waitlist,
            policy=policy,
            normalization=normalization,
        )

    def rank_waitlist_batch(
        self,
        context: Any,
        batch_layouts: Sequence[Any],
        policy: RankingPolicyConfig,
        normalization: str = "whole_batch",
    ) -> Any:
        """Rank an explicit list of waitlist shards."""
        return rank_waitlist(
            context=context,
            raw_waitlist=list(batch_layouts),
            policy=policy,
            normalization=normalization,
        )

    def run_weekend_benchmark(self, request_count: int = 10_000, **kwargs: Any) -> Any:
        """Stream-score N weekend reservations under the 32 MiB peak budget."""
        return run_weekend_scoring_batch(request_count=request_count, **kwargs)

    def triage_closure(
        self,
        closure: dict[str, Any],
        raw_requests: Sequence[dict[str, Any]],
        raw_pools: Sequence[Any],
        policy: RankingPolicyConfig,
        mode: str = "classify",
        **kwargs: Any,
    ) -> Any:
        """Classify a batch against a temporary closure and issue safe slates."""
        return triage_closure_batch(
            closure=closure,
            raw_requests=raw_requests,
            raw_pools=raw_pools,
            policy=policy,
            mode=mode,
            audit_service=self.audit_service,
            **kwargs,
        )
