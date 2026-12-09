"""Shifted LogSumExp, Decimal probability unity, Helmholtz OOD energy, and ECE calibration."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Sequence

from .contracts import CalibrationMetrics, FineScoringError


def shifted_logsumexp(values: Sequence[float]) -> float:
    """Compute log(sum(exp(x_i))) safely by subtracting max(x)."""
    if not values:
        raise FineScoringError("ERR_EMPTY_LOGITS", "Cannot compute LogSumExp of an empty sequence.")
    for val in values:
        if not math.isfinite(val):
            raise FineScoringError("ERR_NON_FINITE_LOGIT", f"Logit must be finite, got {val}.")
    max_val = max(values)
    acc = 0.0
    for val in values:
        acc += math.exp(val - max_val)
    return max_val + math.log(acc)


def shifted_softmax_with_decimal_unity(
    logits: Sequence[float],
    valid_mask: Sequence[bool],
    temperature: float,
    quantum_str: str = "0.00000001",
) -> tuple[list[float], list[Decimal], float]:
    """Compute temperature-scaled shifted softmax on valid positions with exact Decimal unity."""
    if len(logits) != len(valid_mask):
        raise FineScoringError("ERR_MASK_LENGTH_MISMATCH", "logits and valid_mask length mismatch.")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise FineScoringError("ERR_INVALID_TEMPERATURE", f"Temperature must be positive finite, got {temperature}.")

    valid_indices = [idx for idx, flag in enumerate(valid_mask) if flag]
    if not valid_indices:
        zeros_f = [0.0] * len(logits)
        zeros_d = [Decimal("0").quantize(Decimal(quantum_str))] * len(logits)
        return zeros_f, zeros_d, float("inf")

    scaled_valid = [logits[idx] / temperature for idx in valid_indices]
    lse_scaled = shifted_logsumexp(scaled_valid)
    helmholtz_energy = -temperature * lse_scaled

    probs_float = [0.0] * len(logits)
    for idx, s_val in zip(valid_indices, scaled_valid):
        diff = s_val - lse_scaled
        probs_float[idx] = math.exp(diff) if diff > -745.0 else 0.0

    # Normalize float sum defensively against rounding drift.
    total_f = sum(probs_float[idx] for idx in valid_indices)
    if total_f <= 0.0 or not math.isfinite(total_f):
        uniform = 1.0 / len(valid_indices)
        for idx in valid_indices:
            probs_float[idx] = uniform
    else:
        for idx in valid_indices:
            probs_float[idx] /= total_f

    quantum = Decimal(quantum_str)
    probs_dec = [Decimal("0").quantize(quantum)] * len(logits)
    for idx in valid_indices:
        probs_dec[idx] = Decimal(str(probs_float[idx])).quantize(quantum, rounding=ROUND_HALF_UP)

    target_unity = Decimal("1").quantize(quantum)
    residual = target_unity - sum(probs_dec[idx] for idx in valid_indices)
    if residual != Decimal("0"):
        anchor_idx = max(valid_indices, key=lambda i: (probs_dec[i], -i))
        adjusted = probs_dec[anchor_idx] + residual
        if adjusted < Decimal("0"):
            # Fallback if extreme rounding pushed anchor negative: re-distribute cleanly.
            for idx in valid_indices:
                probs_dec[idx] = Decimal("0").quantize(quantum)
            probs_dec[anchor_idx] = target_unity
        else:
            probs_dec[anchor_idx] = adjusted

    return probs_float, probs_dec, helmholtz_energy


def compute_ece_and_nll(
    logits_rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    temperature: float,
    num_bins: int = 10,
) -> tuple[float, float]:
    """Compute top-1 Expected Calibration Error (ECE) and Negative Log-Likelihood."""
    if not logits_rows or len(logits_rows) != len(labels):
        raise FineScoringError("ERR_ECE_INPUT_MISMATCH", "logits_rows and labels must be non-empty and equal length.")
    n = len(logits_rows)
    bin_counts = [0] * num_bins
    bin_conf = [0.0] * num_bins
    bin_acc = [0.0] * num_bins
    nll_sum = 0.0

    for logits, target in zip(logits_rows, labels):
        mask = [True] * len(logits)
        probs, _, _ = shifted_softmax_with_decimal_unity(logits, mask, temperature=temperature)
        pred = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[pred]
        acc = 1.0 if pred == target else 0.0
        target_p = max(probs[target], 1e-12)
        nll_sum -= math.log(target_p)
        b_idx = min(num_bins - 1, int(conf * num_bins))
        bin_counts[b_idx] += 1
        bin_conf[b_idx] += conf
        bin_acc[b_idx] += acc

    ece = 0.0
    for count, sum_c, sum_a in zip(bin_counts, bin_conf, bin_acc):
        if count > 0:
            ece += (count / n) * abs((sum_a / count) - (sum_c / count))
    return ece, nll_sum / n


def fit_temperature_calibration(
    logits_rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    candidates: Sequence[float] | None = None,
) -> CalibrationMetrics:
    """Select temperature minimizing NLL/ECE on labeled calibration pairs."""
    ece_before, nll_before = compute_ece_and_nll(logits_rows, labels, temperature=1.0)
    grid = list(candidates) if candidates else [round(0.4 + 0.1 * i, 2) for i in range(1, 32)]
    best_temp = 1.0
    best_nll = nll_before
    best_ece = ece_before
    for temp in grid:
        ece, nll = compute_ece_and_nll(logits_rows, labels, temperature=temp)
        if (nll, ece) < (best_nll, best_ece):
            best_temp = float(temp)
            best_nll = nll
            best_ece = ece
    return CalibrationMetrics(
        temperature=best_temp,
        ece_before=ece_before,
        ece_after=best_ece,
        nll_before=nll_before,
        nll_after=best_nll,
    )
