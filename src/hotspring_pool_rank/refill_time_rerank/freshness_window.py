"""Half-open [drain_start, refill_end) interval exclusion and exponential freshness decay."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Sequence

from hotspring_pool_rank.bather_ctx_in.contracts import DrainWindowSpec, PoolCandidate

from .contracts import ExcludedPoolRecord, FreshnessRerankError, RerankedPoolSlot


def parse_utc_instant(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string and normalize to UTC."""
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise FreshnessRerankError("ERR_NAIVE_UTC", f"Timestamp '{raw}' must include UTC offset.")
    return dt.astimezone(timezone.utc)


def is_in_half_open_window(instant_utc: datetime, start_utc: datetime, end_utc: datetime) -> bool:
    """Return True iff instant_utc lies in strict half-open [start_utc, end_utc)."""
    if end_utc <= start_utc:
        raise FreshnessRerankError("ERR_EMPTY_HALF_OPEN_INTERVAL", "Half-open interval requires end_utc > start_utc.")
    inst = instant_utc.astimezone(timezone.utc)
    st = start_utc.astimezone(timezone.utc)
    ed = end_utc.astimezone(timezone.utc)
    return st <= inst < ed


def check_pool_cleaning_closure(
    pool: PoolCandidate,
    booking_utc: datetime,
    policy_cleaning_windows: Sequence[dict[str, str]] = (),
) -> ExcludedPoolRecord | None:
    """Check both pool-local and policy-level cleaning windows under [drain_start, refill_end)."""
    windows: list[DrainWindowSpec] = list(pool.drain_windows)
    for item in policy_cleaning_windows:
        if item.get("pool_id") == pool.pool_id:
            windows.append(
                DrainWindowSpec(
                    drain_start_utc=parse_utc_instant(item["drain_start"]),
                    refill_end_utc=parse_utc_instant(item["refill_end"]),
                    reason=str(item.get("reason", "policy_cleaning")),
                )
            )
    for win in windows:
        if is_in_half_open_window(booking_utc, win.drain_start_utc, win.refill_end_utc):
            start_s = win.drain_start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            end_s = win.refill_end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            return ExcludedPoolRecord(
                pool_id=pool.pool_id,
                pool_name=pool.pool_name,
                mineral_type=pool.mineral_type,
                reason_code="EXCLUDED_CLEANING_WINDOW",
                detail=f"{win.reason} [{start_s}, {end_s})",
            )
    return None


def compute_exponential_freshness(
    latest_refill_utc: datetime,
    booking_utc: datetime,
    decay_half_life_hours: float,
    max_stale_hours: float,
) -> tuple[float, float, bool]:
    """Compute (hours_since_refill, freshness_weight, is_stale_exceeded)."""
    if decay_half_life_hours <= 0.0 or not math.isfinite(decay_half_life_hours):
        raise FreshnessRerankError("ERR_INVALID_HALF_LIFE", "decay_half_life_hours must be positive finite.")
    if max_stale_hours <= 0.0 or not math.isfinite(max_stale_hours):
        raise FreshnessRerankError("ERR_INVALID_MAX_STALE", "max_stale_hours must be positive finite.")

    elapsed_sec = (booking_utc.astimezone(timezone.utc) - latest_refill_utc.astimezone(timezone.utc)).total_seconds()
    hours_since_refill = elapsed_sec / 3600.0
    if hours_since_refill > max_stale_hours:
        return hours_since_refill, 0.0, True

    effective_age = max(0.0, hours_since_refill)
    decay_rate = math.log(2.0) / decay_half_life_hours
    freshness_weight = math.exp(-decay_rate * effective_age)
    return hours_since_refill, freshness_weight, False


def enforce_non_consecutive_minerals(slots: Sequence[RerankedPoolSlot]) -> tuple[tuple[RerankedPoolSlot, ...], int]:
    """Re-stabilize adjacent order after exclusions so same-mineral pools do not sit consecutively."""
    remaining = sorted(slots, key=lambda s: (-s.final_score, s.pool_id))
    ordered: list[RerankedPoolSlot] = []
    while remaining:
        chosen_idx = 0
        if ordered:
            prev_mineral = ordered[-1].mineral_type
            for idx, item in enumerate(remaining):
                if item.mineral_type != prev_mineral:
                    chosen_idx = idx
                    break
        picked = remaining.pop(chosen_idx)
        ordered.append(
            RerankedPoolSlot(
                final_rank=len(ordered) + 1,
                pool_id=picked.pool_id,
                pool_name=picked.pool_name,
                mineral_type=picked.mineral_type,
                hours_since_refill=picked.hours_since_refill,
                freshness_weight=picked.freshness_weight,
                diversity_adjusted_score=picked.diversity_adjusted_score,
                final_score=picked.final_score,
                calibrated_prob=picked.calibrated_prob,
            )
        )

    violations = 0
    for idx in range(1, len(ordered)):
        if ordered[idx].mineral_type == ordered[idx - 1].mineral_type:
            violations += 1
    return tuple(ordered), violations
