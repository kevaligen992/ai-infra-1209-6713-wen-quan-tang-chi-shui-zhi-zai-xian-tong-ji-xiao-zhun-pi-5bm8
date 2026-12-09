"""Parsing, UTC normalization, and semantic spa-intent scoring for guest requests."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any

from .contracts import (
    ALLOWED_MINERAL_TYPES,
    MINERAL_ALIAS_MAP,
    PREFERENCE_VALUES,
    BatherBookingContext,
    BatherInputError,
    DrainWindowSpec,
    PoolCandidate,
)

SPA_DOMAIN_KEYWORDS: tuple[str, ...] = (
    "温泉", "汤池", "泡汤", "浸泡", "泉质", "康养", "理疗", "硫磺", "碳酸",
    "重碳酸", "苏打", "氡泉", "海盐", "盐泉", "池", "养身", "养生",
    "hotspring", "hot spring", "thermal", "spa", "mineral", "soak", "pool",
    "sulfur", "bicarbonate", "radon", "saline", "bath", "wellness",
)

NON_SPA_CONFLICT_KEYWORDS: tuple[str, ...] = (
    "ski", "snowboard", "arcade", "casino", "bowling", "karaoke",
    "cinema", "steakhouse", "滑雪", "电玩", "KTV", "影院",
)


def parse_utc_timestamp(raw_value: Any, field_name: str) -> datetime:
    """Parse an ISO-8601 timestamp with explicit offset or Z and normalize to UTC."""
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise BatherInputError("ERR_INVALID_TIMESTAMP", f"Missing or non-string timestamp for {field_name}.", field_name)
    text = raw_value.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise BatherInputError("ERR_INVALID_TIMESTAMP", f"Malformed ISO timestamp '{raw_value}' in {field_name}.", field_name) from exc
    if dt.tzinfo is None:
        raise BatherInputError(
            "ERR_NAIVE_TIMESTAMP",
            f"Timestamp '{raw_value}' in {field_name} must declare explicit UTC/timezone offset.",
            field_name,
        )
    return dt.astimezone(timezone.utc)


def normalize_mineral_token(raw_mineral: Any, allow_any: bool = False) -> str:
    """Normalize Chinese or English mineral spring type aliases into canonical tokens."""
    if not isinstance(raw_mineral, str) or not raw_mineral.strip():
        raise BatherInputError("ERR_INVALID_MINERAL", "Mineral type must be a non-empty string.", "mineral_type")
    key = raw_mineral.strip().lower()
    canonical = MINERAL_ALIAS_MAP.get(key)
    if canonical is None:
        raise BatherInputError("ERR_UNKNOWN_MINERAL", f"Unsupported mineral type '{raw_mineral}'.", "mineral_type")
    if canonical == "any" and not allow_any:
        raise BatherInputError("ERR_INVALID_MINERAL", "Pool mineral_type cannot be 'any'.", "mineral_type")
    if allow_any and canonical not in PREFERENCE_VALUES:
        raise BatherInputError("ERR_UNKNOWN_MINERAL", f"Unsupported preference '{raw_mineral}'.", "mineral_preference")
    if not allow_any and canonical not in ALLOWED_MINERAL_TYPES:
        raise BatherInputError("ERR_UNKNOWN_MINERAL", f"Unsupported pool mineral '{raw_mineral}'.", "mineral_type")
    return canonical


def compute_spa_intent_score(query_text: str, mineral_preference: str) -> float:
    """Estimate thermal-spa domain relevance in [0.0, 1.0] from query tokens."""
    normalized = re.sub(r"\s+", " ", query_text.strip().lower())
    if not normalized:
        return 0.0
    spa_hits = sum(1 for kw in SPA_DOMAIN_KEYWORDS if kw in normalized)
    conflict_hits = sum(1 for kw in NON_SPA_CONFLICT_KEYWORDS if kw in normalized)
    if conflict_hits > 0 and spa_hits == 0:
        return 0.0
    if spa_hits == 0:
        return 0.12 if mineral_preference != "any" else 0.0
    base = min(1.0, 0.35 + 0.18 * spa_hits)
    if mineral_preference != "any":
        base = min(1.0, base + 0.12)
    if conflict_hits > 0:
        base = max(0.0, base - 0.35 * conflict_hits)
    return round(base, 6)


def parse_finite_float(raw_value: Any, field_name: str, low: float | None = None, high: float | None = None) -> float:
    """Parse finite float within optional closed bounds."""
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise BatherInputError("ERR_INVALID_NUMBER", f"Field '{field_name}' must be numeric.", field_name)
    value = float(raw_value)
    if not math.isfinite(value):
        raise BatherInputError("ERR_NON_FINITE_NUMBER", f"Field '{field_name}' must be finite.", field_name)
    if low is not None and value < low:
        raise BatherInputError("ERR_OUT_OF_RANGE", f"Field '{field_name}' ({value}) < {low}.", field_name)
    if high is not None and value > high:
        raise BatherInputError("ERR_OUT_OF_RANGE", f"Field '{field_name}' ({value}) > {high}.", field_name)
    return value


def build_bather_context(raw: dict[str, Any]) -> BatherBookingContext:
    """Validate and construct a BatherBookingContext from raw dictionary payload."""
    if not isinstance(raw, dict):
        raise BatherInputError("ERR_BAD_CONTEXT", "Request context must be a JSON object.", "request")
    request_id = str(raw.get("request_id", "")).strip()
    guest_id = str(raw.get("guest_id", "")).strip()
    if not request_id:
        raise BatherInputError("ERR_MISSING_REQUEST_ID", "request_id is required.", "request_id")
    if not guest_id:
        raise BatherInputError("ERR_MISSING_GUEST_ID", "guest_id is required.", "guest_id")

    query_text = str(raw.get("query_text", "")).strip()
    mineral_pref = normalize_mineral_token(raw.get("mineral_preference", "any"), allow_any=True)
    temp_min = parse_finite_float(raw.get("temp_min_c", 37.5), "temp_min_c", low=25.0, high=50.0)
    temp_max = parse_finite_float(raw.get("temp_max_c", 42.5), "temp_max_c", low=25.0, high=50.0)
    if temp_min > temp_max:
        raise BatherInputError("ERR_INVALID_TEMP_RANGE", f"temp_min_c ({temp_min}) > temp_max_c ({temp_max}).", "temp_min_c")
    crowd_tol = parse_finite_float(raw.get("crowd_tolerance", 0.65), "crowd_tolerance", low=0.0, high=1.0)
    booking_utc = parse_utc_timestamp(raw.get("booking_utc"), "booking_utc")

    raw_slots = raw.get("target_slots", 5)
    if isinstance(raw_slots, bool) or not isinstance(raw_slots, int) or raw_slots < 1 or raw_slots > 50:
        raise BatherInputError("ERR_INVALID_TARGET_SLOTS", "target_slots must be an integer in [1, 50].", "target_slots")

    spa_intent = compute_spa_intent_score(query_text, mineral_pref)
    return BatherBookingContext(
        request_id=request_id,
        guest_id=guest_id,
        query_text=query_text,
        mineral_preference=mineral_pref,
        temp_min_c=temp_min,
        temp_max_c=temp_max,
        crowd_tolerance=crowd_tol,
        booking_utc=booking_utc,
        target_slots=raw_slots,
        spa_intent_score=spa_intent,
    )


def build_pool_candidate(raw: dict[str, Any]) -> PoolCandidate:
    """Validate and normalize one candidate pool dictionary into PoolCandidate."""
    if not isinstance(raw, dict):
        raise BatherInputError("ERR_BAD_POOL_RECORD", "Pool candidate must be a JSON object.", "pool")
    pool_id = str(raw.get("pool_id", "")).strip()
    pool_name = str(raw.get("pool_name", "")).strip()
    if not pool_id or not pool_name:
        raise BatherInputError("ERR_MISSING_POOL_ID", "pool_id and pool_name are required.", "pool_id")

    mineral_type = normalize_mineral_token(raw.get("mineral_type"), allow_any=False)
    mineral_ppm = parse_finite_float(raw.get("mineral_ppm"), "mineral_ppm", low=0.0, high=500000.0)
    water_temp_c = parse_finite_float(raw.get("water_temp_c"), "water_temp_c", low=10.0, high=65.0)
    occupancy_ratio = parse_finite_float(raw.get("occupancy_ratio", 0.5), "occupancy_ratio", low=0.0, high=1.5)
    base_logit = parse_finite_float(raw.get("base_logit", 0.0), "base_logit", low=-1000.0, high=1000.0)

    raw_cap = raw.get("capacity", 20)
    if isinstance(raw_cap, bool) or not isinstance(raw_cap, int) or raw_cap < 1:
        raise BatherInputError("ERR_INVALID_CAPACITY", "capacity must be a positive integer.", "capacity")

    latest_refill = parse_utc_timestamp(raw.get("latest_refill_utc"), "latest_refill_utc")
    raw_windows = raw.get("drain_windows", [])
    if not isinstance(raw_windows, list):
        raise BatherInputError("ERR_INVALID_DRAIN_WINDOWS", "drain_windows must be a list.", "drain_windows")

    parsed_windows: list[DrainWindowSpec] = []
    for win in raw_windows:
        if not isinstance(win, dict):
            raise BatherInputError("ERR_INVALID_DRAIN_WINDOW", "Each drain window must be an object.", "drain_windows")
        start_dt = parse_utc_timestamp(win.get("drain_start"), "drain_start")
        end_dt = parse_utc_timestamp(win.get("refill_end"), "refill_end")
        if end_dt <= start_dt:
            raise BatherInputError("ERR_EMPTY_DRAIN_WINDOW", "refill_end must be strictly after drain_start.", "refill_end")
        reason = str(win.get("reason", "scheduled_cleaning")).strip() or "scheduled_cleaning"
        parsed_windows.append(DrainWindowSpec(drain_start_utc=start_dt, refill_end_utc=end_dt, reason=reason))

    valid_mask = bool(raw.get("valid_mask", True))
    return PoolCandidate(
        pool_id=pool_id,
        pool_name=pool_name,
        mineral_type=mineral_type,
        mineral_ppm=mineral_ppm,
        water_temp_c=water_temp_c,
        occupancy_ratio=occupancy_ratio,
        capacity=raw_cap,
        base_logit=base_logit,
        latest_refill_utc=latest_refill,
        drain_windows=tuple(parsed_windows),
        valid_mask=valid_mask,
    )
