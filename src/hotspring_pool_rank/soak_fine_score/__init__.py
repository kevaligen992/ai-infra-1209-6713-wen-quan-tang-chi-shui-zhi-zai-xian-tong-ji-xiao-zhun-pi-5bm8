"""Shifted LogSumExp fine-ranking, temperature calibration, and Helmholtz OOD detection."""

from .contracts import (
    CalibrationMetrics,
    FineRankCandidate,
    FineScoringResult,
    FineScoringError,
)
from .service import SoakFineScoreService, score_fine_candidates

__all__ = [
    "CalibrationMetrics",
    "FineRankCandidate",
    "FineScoringError",
    "FineScoringResult",
    "SoakFineScoreService",
    "score_fine_candidates",
]
