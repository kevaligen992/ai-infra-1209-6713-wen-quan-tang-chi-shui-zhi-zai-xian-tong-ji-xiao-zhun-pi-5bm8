"""Public service facade for online Welford mineral feature normalization."""

from __future__ import annotations

from typing import Iterable

from .contracts import (
    DEFAULT_EPSILON,
    FEATURE_KEYS,
    MineralFeatureSample,
    NormalizedPoolFeatures,
    WelfordFeatureStats,
    WelfordInputError,
)
from .welford_scaler import (
    OnlineWelfordAccumulator,
    decimal_reference_mean_var,
    fit_welford_bank,
    transform_with_frozen_bank,
)


def compute_welford_summary(
    samples: Iterable[MineralFeatureSample],
    priors: dict[str, dict[str, float | int]] | None = None,
    eps: float = DEFAULT_EPSILON,
) -> dict[str, WelfordFeatureStats]:
    """Compute online Welford summary statistics across valid pool samples."""
    bank = fit_welford_bank(samples, priors=priors, eps=eps)
    return {key: bank[key].snapshot(eps=eps) for key in FEATURE_KEYS}


def normalize_pool_features(
    samples: Iterable[MineralFeatureSample],
    frozen_priors: dict[str, dict[str, float | int]] | None = None,
    eps: float = DEFAULT_EPSILON,
) -> tuple[NormalizedPoolFeatures, ...]:
    """Normalize pool features using frozen priors if provided, else fit-then-freeze."""
    sample_list = list(samples)
    if not sample_list:
        raise WelfordInputError("ERR_EMPTY_FEATURE_BATCH", "Feature batch cannot be empty.")
    if frozen_priors:
        bank = fit_welford_bank((), priors=frozen_priors, eps=eps)
        return transform_with_frozen_bank(sample_list, bank, eps=eps, used_frozen_priors=True)
    bank = fit_welford_bank(sample_list, priors=None, eps=eps)
    return transform_with_frozen_bank(sample_list, bank, eps=eps, used_frozen_priors=False)


class MineralWelfordService:
    """Stateful or frozen Welford normalizer supporting batch-invariant inference."""

    def __init__(
        self,
        priors: dict[str, dict[str, float | int]] | None = None,
        eps: float = DEFAULT_EPSILON,
    ) -> None:
        self.eps = float(eps)
        self._bank = fit_welford_bank((), priors=priors, eps=self.eps)

    def fit_online(self, samples: Iterable[MineralFeatureSample]) -> dict[str, WelfordFeatureStats]:
        """Update internal Welford accumulators with valid training/calibration samples."""
        for sample in samples:
            if not sample.valid_mask:
                continue
            self._bank["mineral_ppm"].update(sample.mineral_ppm)
            self._bank["temp_delta_c"].update(sample.temp_delta_c)
            self._bank["occupancy_ratio"].update(sample.occupancy_ratio)
        return self.stats()

    def stats(self) -> dict[str, WelfordFeatureStats]:
        return {key: self._bank[key].snapshot(eps=self.eps) for key in FEATURE_KEYS}

    def transform_frozen(self, samples: Iterable[MineralFeatureSample]) -> tuple[NormalizedPoolFeatures, ...]:
        """Transform a batch without mutating internal statistics (strict batch invariance)."""
        sample_list = list(samples)
        if not sample_list:
            raise WelfordInputError("ERR_EMPTY_FEATURE_BATCH", "Feature batch cannot be empty.")
        return transform_with_frozen_bank(sample_list, self._bank, eps=self.eps, used_frozen_priors=True)

    def verify_decimal_parity(self, values: list[float]) -> dict[str, float]:
        """Compare Welford single-pass mean/variance against Decimal reference."""
        acc = OnlineWelfordAccumulator("parity_probe")
        for val in values:
            acc.update(val)
        snap = acc.snapshot(eps=0.0)
        ref_mean, ref_var = decimal_reference_mean_var(values)
        return {
            "mean_abs_err": abs(snap.mean - float(ref_mean)),
            "var_abs_err": abs(snap.variance - float(ref_var)),
        }
