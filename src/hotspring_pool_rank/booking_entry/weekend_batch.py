"""Alias module for the memory-bounded weekend batch scoring entry."""

from .streaming_bench import (
    BenchmarkReport,
    StreamScoreRow,
    generate_weekend_requests,
    iter_weekend_score_rows,
    load_bench_pools,
    load_stream_policy,
    run_benchmark,
    run_memory_benchmark,
    run_weekend_scoring_batch,
)

# Common alternative entry names used by batch-style callers/tests.
score_weekend_bookings = run_weekend_scoring_batch
run_weekend_batch = run_weekend_scoring_batch
benchmark_weekend = run_weekend_scoring_batch

__all__ = [
    "BenchmarkReport",
    "StreamScoreRow",
    "generate_weekend_requests",
    "iter_weekend_score_rows",
    "load_bench_pools",
    "load_stream_policy",
    "run_benchmark",
    "run_memory_benchmark",
    "run_weekend_scoring_batch",
    "score_weekend_bookings",
    "run_weekend_batch",
    "benchmark_weekend",
]
