"""Guest thermal context ingestion and pool candidate validation subpackage."""

from .contracts import (
    ALLOWED_MINERAL_TYPES,
    PREFERENCE_VALUES,
    BatherBookingContext,
    BatherInputError,
    DrainWindowSpec,
    ParsedBookingEnvelope,
    PoolCandidate,
)
from .service import BatherContextService, parse_booking_request, parse_pool_catalog

__all__ = [
    "ALLOWED_MINERAL_TYPES",
    "PREFERENCE_VALUES",
    "BatherBookingContext",
    "BatherContextService",
    "BatherInputError",
    "DrainWindowSpec",
    "ParsedBookingEnvelope",
    "PoolCandidate",
    "parse_booking_request",
    "parse_pool_catalog",
]
