"""Memory-bounded streaming scoring for ten-thousand weekend reservations.

The full engine archives every slate into SQLite and keeps hash-keyed stage caches,
which is correct for an online serving process but unsuitable as the memory benchmark
workload. This module instead streams generated (or supplied) weekend requests through
the exact production scoring stages one at a time, retaining only compact rows,
counters and a rolling checksum. Peak Python allocation for 10k requests stays far
below the 32 MiB ceiling.
"""

from __future__ import annotations

import hashlib
import json
import resource
import time
import tracemalloc
from pathlib import Path
from typing import Any, Iterator, Sequence

from hotspring_pool_rank.bather_ctx_in.service import parse_booking_request, parse_pool_catalog
from hotspring_pool_rank.refill_time_rerank.service import RefillTimeRerankService
from hotspring_pool_rank.soak_fine_score.service import score_fine_candidates
from hotspring_pool_rank.spring_cfg_vault.policy_registry import (
    load_json_config_file,
    materialize_policy_config,
    merge_and_validate_policy_payload,
)
from hotspring_pool_rank.spring_div_mix.service import SpringDiversityService

from .contracts import BenchmarkReport, StreamScoreRow

MEMORY_LIMIT_MB_DEFAULT = 32
WEEKEND_KEYWORDS = "周末康养温泉硫磺碳酸氡泉海盐交替浸泡理疗"
MINERAL_ROTATION: tuple[str, ...] = ("sulfur", "bicarbonate", "radon", "saline", "any")
TEMP_RANGES: tuple[tuple[float, float], ...] = (
    (38.5, 42.0),
    (37.5, 41.5),
    (39.0, 43.0),
    (38.0, 41.0),
    (40.0, 43.5),
)
BOOKING_HOURS: tuple[str, ...] = (
    "2026-12-05T09:00:00Z",
    "2026-12-05T14:30:00Z",
    "2026-12-06T08:30:00Z",
    "2026-12-06T11:00:00Z",
    "2026-12-06T16:30:00Z",
    "2026-12-07T10:15:00Z",
    "2026-12-07T15:45:00Z",
)


def default_config_dir() -> Path:
    """Locate the shipped configs directory regardless of the importing module depth."""
    here = Path(__file__).resolve()
    for parent in (here.parents[3], here.parents[4], Path.cwd()):
        candidate = parent / "configs" / "mineral_ranking_policy.json"
        if candidate.is_file():
            return parent / "configs"
    return here.parents[3] / "configs"


def load_stream_policy(
    policy_path: str | Path | None = None,
    schedule_path: str | Path | None = None,
) -> Any:
    """Load and materialize the default policy bundle without opening any SQLite store."""
    cfg_dir = default_config_dir()
    p_path = Path(policy_path) if policy_path else cfg_dir / "mineral_ranking_policy.json"
    s_path = Path(schedule_path) if schedule_path else cfg_dir / "cleaning_schedule_rules.json"
    policy_raw = load_json_config_file(p_path)
    schedule_raw = load_json_config_file(s_path)
    combined = dict(policy_raw)
    combined["cleaning_windows"] = schedule_raw.get("standard_cleaning_windows", [])
    validated = merge_and_validate_policy_payload(combined)
    return materialize_policy_config(1, str(validated["policy_tag"]), "bench-default-hash", validated, "MEMORY")


def load_bench_pools(pools_path: str | Path | None = None) -> tuple[Any, ...]:
    """Load the shared pool catalog once; the benchmark reuses it across all requests."""
    if pools_path is None:
        pools_path = default_config_dir().parent / "sample_data" / "weekend_hotspring_pools.json"
    raw = json.loads(Path(pools_path).read_text(encoding="utf-8"))
    pools, _rejected = parse_pool_catalog(raw)
    return pools


def generate_weekend_requests(count: int, seed: int = 2611) -> Iterator[dict[str, Any]]:
    """Yield ``count`` deterministic, valid weekend booking request dicts without buffering."""
    for i in range(int(count)):
        # Deterministic pseudo-variation (no random module state leakage, no per-item objects kept).
        phase = (i * 37 + seed) % 1000
        mineral = MINERAL_ROTATION[phase % len(MINERAL_ROTATION)]
        tmin, tmax = TEMP_RANGES[(i * 7 + seed) % len(TEMP_RANGES)]
        booking = BOOKING_HOURS[(i * 3 + seed) % len(BOOKING_HOURS)]
        target_slots = 3 + (i % 5)  # 3..7
        crowd_tol = round(0.45 + ((i * 13) % 40) / 100.0, 2)  # 0.45..0.84
        yield {
            "request_id": f"REQ-BENCH-{i:06d}",
            "guest_id": f"GUEST-BENCH-{i % 2000:05d}",
            "query_text": WEEKEND_KEYWORDS if mineral != "any" else "周末温泉汤池康养泡汤",
            "mineral_preference": mineral,
            "temp_min_c": tmin,
            "temp_max_c": tmax,
            "crowd_tolerance": crowd_tol,
            "booking_utc": booking,
            "target_slots": target_slots,
        }


def iter_weekend_score_rows(
    requests: Iterator[dict[str, Any]] | Sequence[dict[str, Any]],
    pools: Sequence[Any],
    policy: Any,
    *,
    sink: Any = None,
) -> Iterator[StreamScoreRow]:
    """Run the production scoring pipeline per request, yielding compact streaming rows."""
    divider = SpringDiversityService()
    reranker = RefillTimeRerankService()
    for raw_request in requests:
        context = parse_booking_request(raw_request)
        fine = score_fine_candidates(context=context, pools=pools, policy=policy)
        if fine.ood_rejected:
            row = StreamScoreRow(
                request_id=context.request_id,
                status_code="OOD_REJECTED",
                ood_reason=fine.ood_reason,
                final_pool_ids=(),
                helmholtz_energy=fine.helmholtz_energy,
                quality_checksum=hashlib.sha256(
                    f"{context.request_id}|OOD|{fine.ood_reason}".encode("utf-8")
                ).hexdigest()[:16],
            )
        else:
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
            )
            final_ids = tuple(slot.pool_id for slot in rerank.ranked_slate)
            digest_src = f"{context.request_id}|{','.join(final_ids)}|{fine.helmholtz_energy:.9f}"
            row = StreamScoreRow(
                request_id=context.request_id,
                status_code="RANK_OK" if final_ids else "NO_AVAILABLE_POOLS",
                ood_reason=fine.ood_reason,
                final_pool_ids=final_ids,
                helmholtz_energy=fine.helmholtz_energy,
                quality_checksum=hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16],
            )
        if sink is not None:
            sink.write(json.dumps(row.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
        yield row


def run_weekend_scoring_batch(
    request_count: int = 10_000,
    *,
    seed: int = 2611,
    policy: Any | None = None,
    pools: Sequence[Any] | None = None,
    requests: Iterator[dict[str, Any]] | Sequence[dict[str, Any]] | None = None,
    output_path: str | Path | None = None,
    memory_limit_mb: int = MEMORY_LIMIT_MB_DEFAULT,
) -> BenchmarkReport:
    """Stream-score ``request_count`` weekend reservations under a 32 MiB peak budget.

    Memory is measured two ways: ``tracemalloc`` peak of Python allocations made by the
    streaming workload (the CI/test-facing number) and process ``ru_maxrss`` (includes
    the interpreter and imported modules). No per-request results are retained.
    """
    request_count = int(request_count)
    if request_count < 1:
        raise ValueError("request_count must be >= 1")
    if policy is None:
        policy = load_stream_policy()
    if pools is None:
        pools = load_bench_pools()

    tracemalloc.start()
    rss_peak_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    sink_handle = None
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sink_handle = out.open("w", encoding="utf-8")

    checksum = hashlib.sha256()
    processed = 0
    rank_ok = 0
    ood = 0
    no_available = 0
    started = time.perf_counter()
    try:
        request_stream = requests if requests is not None else generate_weekend_requests(request_count, seed=seed)
        for row in iter_weekend_score_rows(request_stream, pools, policy, sink=sink_handle):
            processed += 1
            if row.status_code == "RANK_OK":
                rank_ok += 1
            elif row.status_code == "OOD_REJECTED":
                ood += 1
            else:
                no_available += 1
            checksum.update(row.quality_checksum.encode("ascii"))
            checksum.update(b"\n")
    finally:
        if sink_handle is not None:
            sink_handle.close()
    elapsed = time.perf_counter() - started

    _current, peak_py = tracemalloc.get_traced_memory()
    rss_peak_kb = max(rss_peak_before, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_bytes = int(rss_peak_kb) * 1024
    peak_py_mb = peak_py / (1024 * 1024)
    peak_rss_mb = peak_rss_bytes / (1024 * 1024)
    within = peak_py_mb <= float(memory_limit_mb)

    return BenchmarkReport(
        request_count=request_count,
        processed=processed,
        rank_ok_count=rank_ok,
        ood_count=ood,
        no_available_count=no_available,
        elapsed_sec=elapsed,
        checksum=checksum.hexdigest()[:32],
        peak_tracemalloc_bytes=int(peak_py),
        peak_tracemalloc_mb=peak_py_mb,
        peak_rss_bytes=peak_rss_bytes,
        peak_rss_mb=peak_rss_mb,
        memory_limit_mb=int(memory_limit_mb),
        within_memory_limit=within,
    )


#: Shortest public alias matching the CLI ``bench`` vocabulary.
run_memory_benchmark = run_weekend_scoring_batch
run_benchmark = run_weekend_scoring_batch
