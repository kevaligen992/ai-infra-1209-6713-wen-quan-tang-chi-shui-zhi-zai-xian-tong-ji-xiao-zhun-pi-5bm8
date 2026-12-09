"""Public service facade for fine-ranking scoring, OOD gating, and config-hash caching."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from typing import Sequence

from hotspring_pool_rank.bather_ctx_in.contracts import BatherBookingContext, PoolCandidate
from hotspring_pool_rank.mineral_welford.contracts import MineralFeatureSample
from hotspring_pool_rank.mineral_welford.service import MineralWelfordService
from hotspring_pool_rank.spring_cfg_vault.contracts import RankingPolicyConfig

from .contracts import FineRankCandidate, FineScoringError, FineScoringResult
from .energy_calibrator import shifted_softmax_with_decimal_unity


def _compute_temp_delta(water_temp_c: float, temp_min_c: float, temp_max_c: float) -> float:
    if temp_min_c <= water_temp_c <= temp_max_c:
        return 0.0
    return min(abs(water_temp_c - temp_min_c), abs(water_temp_c - temp_max_c))


def _request_fingerprint(context: BatherBookingContext, pools: Sequence[PoolCandidate]) -> str:
    payload = {
        "context": context.to_dict(),
        "pools": [p.to_dict() for p in pools],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def score_fine_candidates(
    context: BatherBookingContext,
    pools: Sequence[PoolCandidate],
    policy: RankingPolicyConfig,
) -> FineScoringResult:
    """Score and calibrate pool candidates for a single guest context (batch-invariant)."""
    if not pools:
        raise FineScoringError("ERR_EMPTY_POOL_SLATE", "Cannot fine-score an empty pool sequence.")

    samples = [
        MineralFeatureSample(
            pool_id=p.pool_id,
            mineral_ppm=p.mineral_ppm,
            temp_delta_c=_compute_temp_delta(p.water_temp_c, context.temp_min_c, context.temp_max_c),
            occupancy_ratio=p.occupancy_ratio,
            valid_mask=p.valid_mask,
        )
        for p in pools
    ]
    welford = MineralWelfordService(priors=policy.welford_priors)
    norm_rows = welford.transform_frozen(samples)

    weights = policy.weights
    is_low_spa_intent = context.spa_intent_score < policy.min_spa_intent_score
    intent_penalty = -6.0 * (1.0 - context.spa_intent_score) if is_low_spa_intent else 0.0

    raw_logits: list[float] = []
    valid_mask: list[bool] = []
    components: list[tuple[float, float, float]] = []

    for pool, norm in zip(pools, norm_rows):
        if not pool.valid_mask:
            raw_logits.append(0.0)
            valid_mask.append(False)
            components.append((0.0, 0.0, 0.0))
            continue

        if context.mineral_preference == pool.mineral_type:
            m_match = 1.0
        elif context.mineral_preference == "any":
            m_match = 0.5
        else:
            m_match = 0.0

        t_delta = _compute_temp_delta(pool.water_temp_c, context.temp_min_c, context.temp_max_c)
        t_fit = math.exp(-0.5 * (t_delta / 1.5) ** 2)
        if pool.occupancy_ratio > context.crowd_tolerance:
            c_comfort = max(0.0, 1.0 - 1.5 * (pool.occupancy_ratio - context.crowd_tolerance))
        else:
            c_comfort = max(0.0, 1.0 - 0.35 * pool.occupancy_ratio)

        logit = (
            weights["base_logit"] * pool.base_logit
            + weights["mineral_match"] * m_match
            + weights["temp_fit"] * t_fit
            + weights["crowd_comfort"] * c_comfort
            + weights["ppm_z_weight"] * norm.z_mineral_ppm
            + intent_penalty
        )
        raw_logits.append(logit)
        valid_mask.append(True)
        components.append((m_match, t_fit, c_comfort))

    probs_f, probs_d, helmholtz_energy = shifted_softmax_with_decimal_unity(
        logits=raw_logits,
        valid_mask=valid_mask,
        temperature=policy.temperature,
        quantum_str=policy.decimal_quantum,
    )

    ood_rejected = False
    ood_reason = "IN_DISTRIBUTION"
    if is_low_spa_intent:
        ood_rejected = True
        ood_reason = "OOD_NON_SPA_REJECTED"
    elif not any(valid_mask):
        ood_rejected = True
        ood_reason = "OOD_NO_VALID_CANDIDATES"
    elif helmholtz_energy > policy.ood_energy_threshold:
        ood_rejected = True
        ood_reason = "OOD_HIGH_FREE_ENERGY"

    ranked_rows: list[FineRankCandidate] = []
    for pool, logit, pf, pd, comp in zip(pools, raw_logits, probs_f, probs_d, components):
        ranked_rows.append(
            FineRankCandidate(
                pool_id=pool.pool_id,
                pool_name=pool.pool_name,
                mineral_type=pool.mineral_type,
                water_temp_c=pool.water_temp_c,
                occupancy_ratio=pool.occupancy_ratio,
                raw_logit=logit,
                calibrated_prob=round(pf, 9),
                calibrated_prob_decimal=str(pd),
                mineral_match_score=comp[0],
                temp_fit_score=comp[1],
                crowd_comfort_score=comp[2],
                valid_mask=pool.valid_mask,
            )
        )

    ranked_rows.sort(key=lambda item: (not item.valid_mask, -item.raw_logit, item.pool_id))
    valid_dec_sum = sum((Decimal(r.calibrated_prob_decimal) for r in ranked_rows if r.valid_mask), Decimal("0"))
    return FineScoringResult(
        request_id=context.request_id,
        config_hash=policy.config_hash,
        policy_version=policy.version,
        helmholtz_energy=helmholtz_energy,
        ood_rejected=ood_rejected,
        ood_reason=ood_reason,
        decimal_prob_sum=str(valid_dec_sum),
        cache_hit=False,
        candidates=tuple(ranked_rows),
    )


class SoakFineScoreService:
    """Config-hash-cached fine-scoring service supporting batch-invariant inference."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], FineScoringResult] = {}
        self.active_config_hash: str = ""
        self.invalidation_count: int = 0

    def invalidate_on_config_change(self, new_config_hash: str, _new_version: int = 0) -> None:
        """Clear stale cached scores whenever upstream policy config_hash changes."""
        if new_config_hash != self.active_config_hash:
            self._cache.clear()
            self.active_config_hash = new_config_hash
            self.invalidation_count += 1

    def score_single(
        self,
        context: BatherBookingContext,
        pools: Sequence[PoolCandidate],
        policy: RankingPolicyConfig,
        use_cache: bool = True,
    ) -> FineScoringResult:
        if self.active_config_hash and self.active_config_hash != policy.config_hash:
            self.invalidate_on_config_change(policy.config_hash, policy.version)
        elif not self.active_config_hash:
            self.active_config_hash = policy.config_hash

        req_fp = _request_fingerprint(context, pools)
        cache_key = (policy.config_hash, req_fp)
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return FineScoringResult(
                request_id=cached.request_id,
                config_hash=cached.config_hash,
                policy_version=cached.policy_version,
                helmholtz_energy=cached.helmholtz_energy,
                ood_rejected=cached.ood_rejected,
                ood_reason=cached.ood_reason,
                decimal_prob_sum=cached.decimal_prob_sum,
                cache_hit=True,
                candidates=cached.candidates,
            )

        result = score_fine_candidates(context=context, pools=pools, policy=policy)
        if use_cache:
            self._cache[cache_key] = result
        return result

    def score_batch(
        self,
        batch_items: Sequence[tuple[BatherBookingContext, Sequence[PoolCandidate]]],
        policy: RankingPolicyConfig,
    ) -> list[FineScoringResult]:
        """Score a batch with strict per-request isolation (batch=1 == batch=N)."""
        return [
            self.score_single(context=ctx, pools=pools, policy=policy, use_cache=False)
            for ctx, pools in batch_items
        ]
