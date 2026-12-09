"""Reservation entry layer: split waitlist batch invariance, streaming 10k scoring, closure triage."""

from .contracts import (
    BenchmarkReport,
    BookingEntryError,
    ClosureDecision,
    ClosureTriageReport,
    DECISION_HOLD_REVIEW,
    DECISION_ISSUE_NOW,
    DECISION_INVALID_REQUEST,
    DECISION_REROUTED,
    SpringQualityScore,
    StreamScoreRow,
    TemporaryClosure,
    WaitlistLayoutReport,
    WaitlistRankOutcome,
)
from .closure_triage import (
    ClosureTriageService,
    TemporaryClosureBoard,
    parse_temporary_closure,
    triage_closure_batch,
)
from .fuzz import run_invariance_fuzz
from .fault_replay import run_fault_replay
from .service import BookingEntryService
from .streaming_bench import (
    generate_weekend_requests,
    iter_weekend_score_rows,
    load_stream_policy,
    load_bench_pools,
    run_weekend_scoring_batch,
    run_benchmark,
    run_memory_benchmark,
)
from .waitlist_batch import (
    NORMALIZATION_POLICY_PRIORS,
    NORMALIZATION_WHOLE_BATCH,
    ParsedWaitlist,
    WaitlistEntryService,
    compute_quality_scores,
    parse_waitlist_layout,
    rank_waitlist,
    rank_waitlist_batch,
)

__all__ = [
    # contracts
    "BenchmarkReport",
    "BookingEntryError",
    "ClosureDecision",
    "ClosureTriageReport",
    "DECISION_HOLD_REVIEW",
    "DECISION_ISSUE_NOW",
    "DECISION_INVALID_REQUEST",
    "DECISION_REROUTED",
    "SpringQualityScore",
    "StreamScoreRow",
    "TemporaryClosure",
    "WaitlistLayoutReport",
    "WaitlistRankOutcome",
    # waitlist batch
    "NORMALIZATION_POLICY_PRIORS",
    "NORMALIZATION_WHOLE_BATCH",
    "ParsedWaitlist",
    "WaitlistEntryService",
    "BookingEntryService",
    "compute_quality_scores",
    "parse_waitlist_layout",
    "rank_waitlist",
    "rank_waitlist_batch",
    # streaming bench
    "generate_weekend_requests",
    "iter_weekend_score_rows",
    "load_stream_policy",
    "load_bench_pools",
    "run_weekend_scoring_batch",
    "run_benchmark",
    "run_memory_benchmark",
    # closure triage
    "ClosureTriageService",
    "TemporaryClosureBoard",
    "parse_temporary_closure",
    "triage_closure_batch",
    # adversarial tooling
    "run_invariance_fuzz",
    "run_fault_replay",
]
