"""Online Welford feature normalization subpackage for pool mineral and thermal signals."""

from .contracts import (
    FEATURE_KEYS,
    MineralFeatureSample,
    NormalizedPoolFeatures,
    WelfordFeatureStats,
    WelfordInputError,
)
from .service import MineralWelfordService, compute_welford_summary, normalize_pool_features
from .welford_scaler import (
    OnlineWelfordAccumulator,
    decimal_reference_mean_var,
    fit_welford_bank,
    merge_welford_banks,
    transform_with_frozen_bank,
)

__all__ = [
    "FEATURE_KEYS",
    "MineralFeatureSample",
    "MineralWelfordService",
    "NormalizedPoolFeatures",
    "OnlineWelfordAccumulator",
    "WelfordFeatureStats",
    "WelfordInputError",
    "compute_welford_summary",
    "decimal_reference_mean_var",
    "fit_welford_bank",
    "merge_welford_banks",
    "normalize_pool_features",
    "transform_with_frozen_bank",
]
