"""Data contracts for Welford online statistics and normalized pool feature vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_KEYS: tuple[str, ...] = ("mineral_ppm", "temp_delta_c", "occupancy_ratio")
DEFAULT_EPSILON: float = 1e-8


class WelfordInputError(ValueError):
    """Raised when feature normalization inputs are invalid or non-finite."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class MineralFeatureSample:
    pool_id: str
    mineral_ppm: float
    temp_delta_c: float
    occupancy_ratio: float
    valid_mask: bool = True


@dataclass(frozen=True)
class WelfordFeatureStats:
    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_dev: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "is_constant": self.is_constant,
        }


@dataclass(frozen=True)
class NormalizedPoolFeatures:
    pool_id: str
    z_mineral_ppm: float
    z_temp_delta_c: float
    z_occupancy_ratio: float
    valid_mask: bool
    used_frozen_priors: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "z_mineral_ppm": round(self.z_mineral_ppm, 9),
            "z_temp_delta_c": round(self.z_temp_delta_c, 9),
            "z_occupancy_ratio": round(self.z_occupancy_ratio, 9),
            "valid_mask": self.valid_mask,
            "used_frozen_priors": self.used_frozen_priors,
        }
