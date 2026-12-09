"""Numerically stable single-pass Welford accumulators and zero-variance safe scaling."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Iterable

from .contracts import (
    DEFAULT_EPSILON,
    FEATURE_KEYS,
    MineralFeatureSample,
    NormalizedPoolFeatures,
    WelfordFeatureStats,
    WelfordInputError,
)


class OnlineWelfordAccumulator:
    """Single-pass Welford mean/M2 tracker immune to catastrophic cancellation."""

    def __init__(self, feature_name: str, count: int = 0, mean: float = 0.0, m2: float = 0.0) -> None:
        if count < 0 or not math.isfinite(mean) or not math.isfinite(m2) or m2 < 0.0:
            raise WelfordInputError("ERR_INVALID_WELFORD_PRIOR", f"Invalid prior state for {feature_name}.")
        self.feature_name = feature_name
        self.count = int(count)
        self.mean = float(mean)
        self.m2 = float(m2)

    def update(self, value: float) -> None:
        """Incorporate a single finite observation via Welford's recurrence."""
        if not math.isfinite(value):
            raise WelfordInputError("ERR_NON_FINITE_FEATURE", f"Non-finite value in {self.feature_name}: {value}")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 = max(0.0, self.m2 + delta * delta2)

    def merge(self, other: OnlineWelfordAccumulator) -> OnlineWelfordAccumulator:
        """Merge two independent Welford accumulators using Chan's parallel formula."""
        if self.feature_name != other.feature_name:
            raise WelfordInputError("ERR_FEATURE_MISMATCH", "Cannot merge accumulators of different features.")
        if other.count == 0:
            return OnlineWelfordAccumulator(self.feature_name, self.count, self.mean, self.m2)
        if self.count == 0:
            return OnlineWelfordAccumulator(other.feature_name, other.count, other.mean, other.m2)
        total = self.count + other.count
        delta = other.mean - self.mean
        new_mean = self.mean + delta * (other.count / total)
        new_m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        return OnlineWelfordAccumulator(self.feature_name, total, new_mean, max(0.0, new_m2))

    def snapshot(self, eps: float = DEFAULT_EPSILON) -> WelfordFeatureStats:
        """Export population variance and stabilized standard deviation sqrt(var + eps)."""
        if self.count == 0:
            return WelfordFeatureStats(
                feature_name=self.feature_name,
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                std_dev=math.sqrt(eps),
                is_constant=True,
            )
        variance = max(0.0, self.m2 / self.count)
        std_dev = math.sqrt(variance + eps)
        return WelfordFeatureStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=variance,
            std_dev=std_dev,
            is_constant=(variance <= 1e-18),
        )

    def normalize(self, value: float, eps: float = DEFAULT_EPSILON) -> float:
        """Center and scale value safely using sqrt(variance + eps)."""
        if not math.isfinite(value):
            raise WelfordInputError("ERR_NON_FINITE_FEATURE", f"Non-finite value for normalization: {value}")
        if self.count == 0:
            return 0.0
        stats = self.snapshot(eps=eps)
        if stats.is_constant and abs(value - stats.mean) <= 1e-12:
            return 0.0
        return (value - stats.mean) / stats.std_dev


def decimal_reference_mean_var(values: Iterable[float]) -> tuple[Decimal, Decimal]:
    """High-precision Decimal reference mean and population variance for calibration checks."""
    dec_vals = [Decimal(str(v)) for v in values]
    if not dec_vals:
        return Decimal("0"), Decimal("0")
    n = Decimal(len(dec_vals))
    mean = sum(dec_vals) / n
    var = sum((x - mean) * (x - mean) for x in dec_vals) / n
    return mean, var


def fit_welford_bank(
    samples: Iterable[MineralFeatureSample],
    priors: dict[str, dict[str, float | int]] | None = None,
    eps: float = DEFAULT_EPSILON,
) -> dict[str, OnlineWelfordAccumulator]:
    """Fit Welford accumulators over valid samples, optionally seeded by frozen priors."""
    bank: dict[str, OnlineWelfordAccumulator] = {}
    for key in FEATURE_KEYS:
        prior = (priors or {}).get(key)
        if prior:
            bank[key] = OnlineWelfordAccumulator(
                feature_name=key,
                count=int(prior.get("count", 0)),
                mean=float(prior.get("mean", 0.0)),
                m2=float(prior.get("m2", 0.0)),
            )
        else:
            bank[key] = OnlineWelfordAccumulator(feature_name=key)

    for sample in samples:
        if not sample.valid_mask:
            continue
        bank["mineral_ppm"].update(sample.mineral_ppm)
        bank["temp_delta_c"].update(sample.temp_delta_c)
        bank["occupancy_ratio"].update(sample.occupancy_ratio)

    # Touch snapshot once to ensure finite state across all keys.
    for acc in bank.values():
        acc.snapshot(eps=eps)
    return bank


def merge_welford_banks(
    banks: Iterable[dict[str, OnlineWelfordAccumulator]],
) -> dict[str, OnlineWelfordAccumulator]:
    """Merge independently fitted per-shard Welford banks via Chan's parallel formula.

    Enables partitioned/streaming waitlist ingestion: each shard fits its own bank with
    a single pass, then the shard banks are merged into one global frozen bank whose
    statistics equal (to floating-point rounding) a single pass over the whole batch.
    """
    merged: dict[str, OnlineWelfordAccumulator] | None = None
    for bank in banks:
        if merged is None:
            merged = {key: OnlineWelfordAccumulator(key, acc.count, acc.mean, acc.m2) for key, acc in bank.items()}
            continue
        for key in FEATURE_KEYS:
            merged[key] = merged[key].merge(bank[key])
    if merged is None:
        return {key: OnlineWelfordAccumulator(feature_name=key) for key in FEATURE_KEYS}
    return merged


def transform_with_frozen_bank(
    samples: Iterable[MineralFeatureSample],
    bank: dict[str, OnlineWelfordAccumulator],
    eps: float = DEFAULT_EPSILON,
    used_frozen_priors: bool = True,
) -> tuple[NormalizedPoolFeatures, ...]:
    """Transform samples independently using a frozen Welford bank (batch-invariant)."""
    output: list[NormalizedPoolFeatures] = []
    for sample in samples:
        if not sample.valid_mask:
            output.append(
                NormalizedPoolFeatures(
                    pool_id=sample.pool_id,
                    z_mineral_ppm=0.0,
                    z_temp_delta_c=0.0,
                    z_occupancy_ratio=0.0,
                    valid_mask=False,
                    used_frozen_priors=used_frozen_priors,
                )
            )
            continue
        output.append(
            NormalizedPoolFeatures(
                pool_id=sample.pool_id,
                z_mineral_ppm=bank["mineral_ppm"].normalize(sample.mineral_ppm, eps=eps),
                z_temp_delta_c=bank["temp_delta_c"].normalize(sample.temp_delta_c, eps=eps),
                z_occupancy_ratio=bank["occupancy_ratio"].normalize(sample.occupancy_ratio, eps=eps),
                valid_mask=True,
                used_frozen_priors=used_frozen_priors,
            )
        )
    return tuple(output)
