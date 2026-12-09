"""Public service facade for guest thermal context and pool catalog ingestion."""

from __future__ import annotations

from typing import Any

from .context_parser import build_bather_context, build_pool_candidate
from .contracts import (
    BatherBookingContext,
    BatherInputError,
    ParsedBookingEnvelope,
    PoolCandidate,
)


def parse_booking_request(raw_request: dict[str, Any]) -> BatherBookingContext:
    """Validate and normalize a guest thermal booking request."""
    return build_bather_context(raw_request)


def parse_pool_catalog(
    raw_pools: list[dict[str, Any]],
    allow_partial_rejection: bool = True,
) -> tuple[tuple[PoolCandidate, ...], tuple[dict[str, str], ...]]:
    """Parse pool candidate list, isolating malformed rows when allow_partial_rejection is True."""
    if not isinstance(raw_pools, list) or not raw_pools:
        raise BatherInputError("ERR_EMPTY_POOLS", "Pool candidate list must be a non-empty JSON array.", "pools")
    accepted: list[PoolCandidate] = []
    rejected: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_pools):
        try:
            candidate = build_pool_candidate(item)
            if candidate.pool_id in seen_ids:
                raise BatherInputError(
                    "ERR_DUPLICATE_POOL_ID",
                    f"Duplicate pool_id '{candidate.pool_id}' at index {idx}.",
                    "pool_id",
                )
            seen_ids.add(candidate.pool_id)
            accepted.append(candidate)
        except BatherInputError as exc:
            if not allow_partial_rejection:
                raise
            pid = str(item.get("pool_id", f"index:{idx}")) if isinstance(item, dict) else f"index:{idx}"
            rejected.append({"pool_id": pid, "error_code": exc.error_code, "message": str(exc)})
    if not accepted:
        raise BatherInputError("ERR_NO_VALID_POOLS", "All pool candidate records failed validation.", "pools")
    return tuple(accepted), tuple(rejected)


class BatherContextService:
    """Service entrypoint ingesting booking requests and pool catalogs into typed envelopes."""

    def ingest_envelope(
        self,
        raw_request: dict[str, Any],
        raw_pools: list[dict[str, Any]],
        allow_partial_rejection: bool = True,
    ) -> ParsedBookingEnvelope:
        context = parse_booking_request(raw_request)
        pools, rejected = parse_pool_catalog(raw_pools, allow_partial_rejection=allow_partial_rejection)
        return ParsedBookingEnvelope(context=context, pools=pools, rejected_pools=rejected)
