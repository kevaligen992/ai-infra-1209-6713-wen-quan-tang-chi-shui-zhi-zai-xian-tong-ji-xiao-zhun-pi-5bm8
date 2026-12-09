"""Randomized split/shuffle/padding invariance fuzzer for the booking entry."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

from hotspring_pool_rank.bather_ctx_in.service import parse_booking_request
from hotspring_pool_rank.booking_entry.streaming_bench import load_stream_policy
from hotspring_pool_rank.booking_entry.waitlist_batch import WaitlistEntryService
from hotspring_pool_rank.mineral_welford.welford_scaler import (
    fit_welford_bank,
    merge_welford_banks,
)
from hotspring_pool_rank.soak_fine_score.service import build_feature_samples


def _load_base() -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    root = Path(__file__).resolve().parents[3]
    pools = json.loads((root / "sample_data" / "weekend_hotspring_pools.json").read_text(encoding="utf-8"))
    req = json.loads((root / "sample_data" / "bather_booking_requests.json").read_text(encoding="utf-8"))[0]
    return parse_booking_request(req), pools, load_stream_policy()


def run_invariance_fuzz(cases: int = 120, seed: int = 2611) -> dict[str, Any]:
    """Generate random layouts and assert score/list invariance for every case."""
    ctx, base_pools, policy = _load_base()
    service = WaitlistEntryService()
    rng = random.Random(seed)
    mismatches: list[dict[str, Any]] = []
    merge_max_err = 0.0
    layouts_tested = 0

    for case_idx in range(int(cases)):
        # Random subset (keep at least 2 pools), random shuffle.
        subset_size = rng.randint(2, len(base_pools))
        chosen = rng.sample(base_pools, subset_size)
        rng.shuffle(chosen)

        # Whole canonical reference through the entry.
        ref = service.rank(ctx, chosen, policy, normalization="whole_batch")
        ref_q = {q.pool_id: q.to_dict() for q in ref.quality_scores}

        # Random partition into 1..len chunks.
        cuts = sorted(rng.sample(range(1, len(chosen)), rng.randint(1, max(1, len(chosen) - 1))))
        bounds = [0, *cuts, len(chosen)]
        shards = [chosen[bounds[i] : bounds[i + 1]] for i in range(len(bounds) - 1)]

        variants: dict[str, Any] = {
            "shards": shards,
            "shuffled": list(reversed(chosen)),
        }
        # Padding with empty slots and masked filler (filler appears once globally).
        padded: list[list[Any]] = []
        for shard in shards:
            block: list[Any] = []
            for pool in shard:
                if rng.random() < 0.35:
                    block.append(None)
                block.append(copy.deepcopy(pool))
            if rng.random() < 0.2:
                block.append({})
            padded.append(block)
        if rng.random() < 0.5:
            filler = copy.deepcopy(base_pools[0])
            filler["pool_id"] = f"POOL-FUZZ-PAD-{case_idx}"
            filler["valid_mask"] = False
            padded[-1].append(filler)
        variants["padded_shards"] = padded
        variants["dict_batches"] = {"batches": [list(reversed(s)) for s in shards]}

        for layout_name, layout in variants.items():
            layouts_tested += 1
            try:
                outcome = service.rank(ctx, layout, policy, normalization="whole_batch")
            except Exception as exc:  # noqa: BLE001
                mismatches.append({"case": case_idx, "layout": layout_name, "error": repr(exc)})
                continue
            if outcome.final_pool_ids != ref.final_pool_ids:
                mismatches.append(
                    {
                        "case": case_idx,
                        "layout": layout_name,
                        "kind": "final_ids",
                        "reference": list(ref.final_pool_ids),
                        "actual": list(outcome.final_pool_ids),
                    }
                )
            # Masked/empty slots are shielded by contract; compare real pool scores only.
            ref_q = {q.pool_id: q.to_dict() for q in ref.quality_scores if q.valid_mask}
            q_other = {q.pool_id: q.to_dict() for q in outcome.quality_scores if q.valid_mask}
            if q_other != ref_q:
                # Find the first diverging field for a useful report.
                diffs = []
                for pid, qd in ref_q.items():
                    if q_other.get(pid) != qd:
                        diffs.append({"pool_id": pid, "ref": qd, "actual": q_other.get(pid)})
                        break
                mismatches.append({"case": case_idx, "layout": layout_name, "kind": "quality", "diffs": diffs})

        # Verify shard-bank merging matches a single whole-batch pass numerically.
        from hotspring_pool_rank.bather_ctx_in.service import parse_pool_catalog

        parsed_pools, _ = parse_pool_catalog(chosen)
        samples = build_feature_samples(ctx, parsed_pools)
        single = fit_welford_bank(samples, priors=None)
        shard_banks = []
        for shard in shards:
            shard_candidates, _ = parse_pool_catalog(shard)
            shard_samples = build_feature_samples(ctx, shard_candidates)
            shard_banks.append(fit_welford_bank(shard_samples, priors=None))
        merged = merge_welford_banks(shard_banks)
        for key in ("mineral_ppm", "temp_delta_c", "occupancy_ratio"):
            err = abs(merged[key].mean - single[key].mean)
            merge_max_err = max(merge_max_err, err)

    return {
        "mode": "invariance-fuzz",
        "cases": int(cases),
        "layouts_tested": layouts_tested,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:10],
        "merge_mean_max_abs_err": merge_max_err,
        "passed": not mismatches and merge_max_err < 1e-9,
    }
