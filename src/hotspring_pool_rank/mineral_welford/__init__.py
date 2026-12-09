"""Online Welford feature normalization subpackage for pool mineral and thermal signals."""

from .contracts import (
    FEATURE_KEYS,
    MineralFeatureSample,
    NormalizedPoolFeatures,
    WelfordFeatureStats,
    WelfordInputError,
)
from .service import MineralWelfordService, compute_welford_summary, normalize_pool_features

__all__ = [
    "FEATURE_KEYS",
    "MineralFeatureSample",
    "MineralWelfordService",
    "NormalizedPoolFeatures",
    "WelfordFeatureStats",
    "WelfordInputError",
    "compute_welford_summary",
    "normalize_pool_features",
]
