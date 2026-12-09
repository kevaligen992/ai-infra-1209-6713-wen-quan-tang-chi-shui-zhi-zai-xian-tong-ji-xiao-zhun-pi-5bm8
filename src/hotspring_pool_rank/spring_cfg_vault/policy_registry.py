"""Validation and canonicalization of mineral ranking and cleaning-window policies."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from .contracts import PolicyValidationError, RankingPolicyConfig

REQUIRED_WEIGHT_KEYS: tuple[str, ...] = (
    "base_logit",
    "mineral_match",
    "temp_fit",
    "crowd_comfort",
    "ppm_z_weight",
)

MINERAL_KEYS: tuple[str, ...] = ("sulfur", "bicarbonate", "radon", "saline")


def _finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PolicyValidationError("ERR_INVALID_POLICY_TYPE", f"Policy field '{name}' must be numeric.")
    num = float(val)
    if not math.isfinite(num):
        raise PolicyValidationError("ERR_NON_FINITE_POLICY", f"Policy field '{name}' must be finite.")
    return num


def _parse_iso_checked(raw: Any, field_name: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise PolicyValidationError("ERR_INVALID_CLEANING_WINDOW", f"Missing timestamp '{field_name}'.")
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise PolicyValidationError("ERR_INVALID_CLEANING_WINDOW", f"Bad ISO timestamp '{raw}' in {field_name}.") from exc
    if dt.tzinfo is None:
        raise PolicyValidationError("ERR_NAIVE_CLEANING_WINDOW", f"Timestamp '{raw}' must include timezone offset.")
    return dt


def load_json_config_file(path: str | Path) -> dict[str, Any]:
    """Read a JSON configuration file safely."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise PolicyValidationError("ERR_POLICY_FILE_MISSING", f"Config file not found: {cfg_path}")
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyValidationError("ERR_POLICY_FILE_CORRUPT", f"Failed to parse config {cfg_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PolicyValidationError("ERR_POLICY_ROOT_TYPE", f"Config {cfg_path} must be a JSON object.")
    return data


def merge_and_validate_policy_payload(
    raw_policy: dict[str, Any],
    base_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge partial policy updates onto base_policy and validate all invariants."""
    if not isinstance(raw_policy, dict):
        raise PolicyValidationError("ERR_INVALID_POLICY_PAYLOAD", "Policy payload must be a JSON object.")
    merged: dict[str, Any] = json.loads(json.dumps(base_policy or {}))
    for section in ("weights", "calibration", "diversity", "freshness", "welford_priors"):
        if section in raw_policy:
            if not isinstance(raw_policy[section], dict):
                raise PolicyValidationError("ERR_INVALID_POLICY_SECTION", f"Section '{section}' must be an object.")
            existing = dict(merged.get(section, {}))
            existing.update(raw_policy[section])
            merged[section] = existing
    if "cleaning_windows" in raw_policy:
        merged["cleaning_windows"] = raw_policy["cleaning_windows"]
    if "policy_tag" in raw_policy:
        merged["policy_tag"] = raw_policy["policy_tag"]

    weights_raw = merged.get("weights", {})
    weights: dict[str, float] = {}
    for key in REQUIRED_WEIGHT_KEYS:
        if key not in weights_raw:
            raise PolicyValidationError("ERR_MISSING_WEIGHT", f"Missing required weight '{key}'.")
        weights[key] = _finite_float(weights_raw[key], f"weights.{key}")

    cal_raw = merged.get("calibration", {})
    temperature = _finite_float(cal_raw.get("temperature", 1.0), "calibration.temperature")
    if temperature <= 0.0:
        raise PolicyValidationError("ERR_INVALID_TEMPERATURE", "calibration.temperature must be > 0.")
    ood_threshold = _finite_float(cal_raw.get("ood_energy_threshold", -0.35), "calibration.ood_energy_threshold")
    min_spa_intent = _finite_float(cal_raw.get("min_spa_intent_score", 0.25), "calibration.min_spa_intent_score")
    if not (0.0 <= min_spa_intent <= 1.0):
        raise PolicyValidationError("ERR_INVALID_INTENT_THRESHOLD", "min_spa_intent_score must be in [0, 1].")
    quantum = str(cal_raw.get("decimal_quantum", "0.00000001"))

    div_raw = merged.get("diversity", {})
    win_size = div_raw.get("sliding_window_size", 2)
    max_consec = div_raw.get("max_consecutive_same_mineral", 1)
    target_slots = div_raw.get("target_slots", 7)
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (win_size, max_consec, target_slots)):
        raise PolicyValidationError("ERR_INVALID_DIVERSITY_PARAM", "Diversity window/consec/target_slots must be positive ints.")
    shares_raw = div_raw.get("mineral_shares", {})
    if not isinstance(shares_raw, dict):
        raise PolicyValidationError("ERR_INVALID_MINERAL_SHARES", "mineral_shares must be an object.")
    shares: dict[str, float] = {}
    for mkey in MINERAL_KEYS:
        val = _finite_float(shares_raw.get(mkey, 0.25), f"mineral_shares.{mkey}")
        if val < 0.0:
            raise PolicyValidationError("ERR_NEGATIVE_MINERAL_SHARE", f"Share for '{mkey}' cannot be negative.")
        shares[mkey] = val
    if sum(shares.values()) <= 0.0:
        raise PolicyValidationError("ERR_ZERO_MINERAL_SHARES", "Sum of mineral_shares must be positive.")

    fresh_raw = merged.get("freshness", {})
    half_life = _finite_float(fresh_raw.get("decay_half_life_hours", 6.0), "freshness.decay_half_life_hours")
    if half_life <= 0.0:
        raise PolicyValidationError("ERR_INVALID_HALF_LIFE", "decay_half_life_hours must be > 0.")
    alpha = _finite_float(fresh_raw.get("freshness_blend_alpha", 0.35), "freshness.freshness_blend_alpha")
    if not (0.0 <= alpha <= 1.0):
        raise PolicyValidationError("ERR_INVALID_ALPHA", "freshness_blend_alpha must be in [0, 1].")
    max_stale = _finite_float(fresh_raw.get("max_stale_hours", 36.0), "freshness.max_stale_hours")
    if max_stale <= 0.0:
        raise PolicyValidationError("ERR_INVALID_MAX_STALE", "max_stale_hours must be > 0.")

    windows_raw = merged.get("cleaning_windows", [])
    if not isinstance(windows_raw, list):
        raise PolicyValidationError("ERR_INVALID_CLEANING_WINDOW", "cleaning_windows must be a list.")
    clean_windows: list[dict[str, str]] = []
    for item in windows_raw:
        if not isinstance(item, dict):
            raise PolicyValidationError("ERR_INVALID_CLEANING_WINDOW", "Cleaning window entry must be an object.")
        pool_id = str(item.get("pool_id", "")).strip()
        if not pool_id:
            raise PolicyValidationError("ERR_INVALID_CLEANING_WINDOW", "Cleaning window requires pool_id.")
        start_dt = _parse_iso_checked(item.get("drain_start"), "drain_start")
        end_dt = _parse_iso_checked(item.get("refill_end"), "refill_end")
        if end_dt <= start_dt:
            raise PolicyValidationError("ERR_EMPTY_CLEANING_WINDOW", "refill_end must be strictly after drain_start.")
        clean_windows.append(
            {
                "pool_id": pool_id,
                "drain_start": str(item["drain_start"]),
                "refill_end": str(item["refill_end"]),
                "reason": str(item.get("reason", "scheduled_cleaning")),
            }
        )

    priors = merged.get("welford_priors", {})
    if not isinstance(priors, dict):
        raise PolicyValidationError("ERR_INVALID_WELFORD_PRIORS", "welford_priors must be an object.")

    return {
        "policy_tag": str(merged.get("policy_tag", "custom-policy")).strip() or "custom-policy",
        "weights": weights,
        "calibration": {
            "temperature": temperature,
            "ood_energy_threshold": ood_threshold,
            "min_spa_intent_score": min_spa_intent,
            "decimal_quantum": quantum,
        },
        "diversity": {
            "sliding_window_size": win_size,
            "max_consecutive_same_mineral": max_consec,
            "target_slots": target_slots,
            "mineral_shares": shares,
        },
        "freshness": {
            "decay_half_life_hours": half_life,
            "freshness_blend_alpha": alpha,
            "max_stale_hours": max_stale,
        },
        "welford_priors": priors,
        "cleaning_windows": clean_windows,
    }


def materialize_policy_config(
    version: int,
    policy_tag: str,
    config_hash: str,
    payload: dict[str, Any],
    storage_mode: str,
) -> RankingPolicyConfig:
    """Convert validated dictionary payload into typed RankingPolicyConfig."""
    cal = payload["calibration"]
    div = payload["diversity"]
    fresh = payload["freshness"]
    return RankingPolicyConfig(
        version=int(version),
        policy_tag=policy_tag,
        config_hash=config_hash,
        weights={k: float(v) for k, v in payload["weights"].items()},
        temperature=float(cal["temperature"]),
        ood_energy_threshold=float(cal["ood_energy_threshold"]),
        min_spa_intent_score=float(cal["min_spa_intent_score"]),
        decimal_quantum=str(cal["decimal_quantum"]),
        sliding_window_size=int(div["sliding_window_size"]),
        max_consecutive_same_mineral=int(div["max_consecutive_same_mineral"]),
        target_slots=int(div["target_slots"]),
        mineral_shares={k: float(v) for k, v in div["mineral_shares"].items()},
        decay_half_life_hours=float(fresh["decay_half_life_hours"]),
        freshness_blend_alpha=float(fresh["freshness_blend_alpha"]),
        max_stale_hours=float(fresh["max_stale_hours"]),
        welford_priors=dict(payload.get("welford_priors", {})),
        cleaning_windows=tuple(dict(w) for w in payload.get("cleaning_windows", [])),
        storage_mode=storage_mode,
    )
