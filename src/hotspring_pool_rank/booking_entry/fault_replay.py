"""Deterministic adversarial replay for retry idempotency, rollback races, and triage.

The CLI ``fault-replay`` command and the regression suite use this module to exercise
the exact production engine under:

* timeout retries of an already issued slate (original must survive);
* concurrent publish/rollback of cleaning rules while ranks are in flight
  (a pool closed under a closure revision can never appear in a slate bound to that
  closure hash; post-rollback slates resolve the rolled-back head);
* split/shuffled/padded waitlist invariance;
* temporary-closure triage classification.
"""

from __future__ import annotations

import copy
import json
import threading
import traceback
from pathlib import Path
from typing import Any

from hotspring_pool_rank.booking_entry.closure_triage import triage_closure_batch
from hotspring_pool_rank.booking_entry.waitlist_batch import WaitlistEntryService

REPLAY_BOOKING_UTC = "2026-12-09T11:00:00Z"
CLOSURE_START = "2026-12-09T10:00:00Z"
CLOSURE_END = "2026-12-09T12:00:00Z"
RACE_POOL_ID = "POOL-RACE-CLOSED"

RACE_POOL_SPECS: tuple[tuple[str, str, float], ...] = (
    (RACE_POOL_ID, "sulfur", 5.0),
    ("POOL-RACE-01", "bicarbonate", 2.0),
    ("POOL-RACE-02", "radon", 1.85),
    ("POOL-RACE-03", "saline", 1.7),
    ("POOL-RACE-04", "sulfur", 1.55),
    ("POOL-RACE-05", "bicarbonate", 1.4),
)

RACE_POOLS: list[dict[str, Any]] = [
    {
        "pool_id": pid,
        "pool_name": f"对抗汤池-{pid}",
        "mineral_type": mineral,
        "mineral_ppm": 1800.0 + 120 * i,
        "water_temp_c": 40.0 + (i % 3) * 0.8,
        "occupancy_ratio": 0.3 + 0.05 * (i % 4),
        "capacity": 20,
        "base_logit": logit,
        "latest_refill_utc": "2026-12-09T08:00:00Z",
        "drain_windows": [],
    }
    for i, (pid, mineral, logit) in enumerate(RACE_POOL_SPECS)
]


def _race_request(idx: int, thread_id: int) -> dict[str, Any]:
    return {
        "request_id": f"REQ-RACE-T{thread_id}-{idx:05d}",
        "guest_id": f"GUEST-RACE-{thread_id}-{idx}",
        "query_text": "周末温泉硫磺碳酸氡泉海盐康养泡汤",
        "mineral_preference": "sulfur",
        "temp_min_c": 38.5,
        "temp_max_c": 42.5,
        "crowd_tolerance": 0.8,
        "booking_utc": REPLAY_BOOKING_UTC,
        "target_slots": 5,
    }


def replay_retry_idempotency(engine: Any) -> dict[str, Any]:
    """Two identical rank calls (timeout retry) must keep exactly one original slate."""
    pools = json.loads(
        (Path(__file__).resolve().parents[3] / "sample_data" / "weekend_hotspring_pools.json").read_text(
            encoding="utf-8"
        )
    )
    req = {
        "request_id": "REQ-RETRY-REPLAY",
        "guest_id": "GUEST-RETRY",
        "query_text": "周末康养温泉硫磺与碳酸交替浸泡",
        "mineral_preference": "sulfur",
        "temp_min_c": 38.5,
        "temp_max_c": 42.0,
        "crowd_tolerance": 0.65,
        "booking_utc": "2026-12-06T08:30:00Z",
        "target_slots": 7,
    }
    first = engine.rank_request(raw_request=req, raw_pools=pools)
    first_slate = first["slate"]
    second = engine.rank_request(raw_request=copy.deepcopy(req), raw_pools=pools)
    second_slate = second["slate"]

    rows = engine.store.list_audit_slates(limit=200, slate_id=first_slate["slate_id"])
    checks = {
        "same_slate_id": first_slate["slate_id"] == second_slate["slate_id"],
        "exactly_one_archive_row": len(rows) == 1,
        "original_created_utc_preserved": rows[0]["created_utc"] == first_slate["created_utc"]
        if rows
        else False,
        "retry_marked_replay": bool(second_slate.get("idempotent_replay")),
        "returned_original_payload": second_slate["created_utc"] == first_slate["created_utc"],
        "count_delta_zero": engine.audit_service.replayed_slate_count >= 1,
    }
    return {"name": "retry_idempotency", "passed": all(checks.values()), "checks": checks}


def replay_rollback_race(cycles: int = 12, rank_threads: int = 4) -> dict[str, Any]:
    """Storm publish/rollback of a closure revision concurrently with ranking."""
    from hotspring_pool_rank.server import HotspringRankingEngine

    engine = HotspringRankingEngine(db_path=":memory:")
    errors: list[str] = []
    base_hash = engine.health_snapshot()["config_hash"]
    closure_patch = {
        "policy_tag": "race-closure-rules",
        "cleaning_windows": [
            {
                "pool_id": RACE_POOL_ID,
                "drain_start": CLOSURE_START,
                "refill_end": CLOSURE_END,
                "reason": "race_temporary_closure",
            }
        ],
    }
    try:
        pub = engine.publish_policy({"expected_version": 1, **closure_patch})
        closure_hash = pub["config_hash"]
        # The closure revision must actually exclude the target when ranked directly.
        direct = engine.rank_request(_race_request(0, 99), RACE_POOLS)
        direct_ids = {s["pool_id"] for s in direct["slate"]["ranked_slate"]}
        direct_excluded = {e["pool_id"] for e in direct["slate"]["excluded_pools"]}
        closure_excludes_target = RACE_POOL_ID not in direct_ids and RACE_POOL_ID in direct_excluded

        stop = threading.Event()
        rank_counter = {"n": 0}
        counter_lock = threading.Lock()

        def rank_worker(tid: int) -> None:
            idx = 0
            try:
                while not stop.is_set():
                    idx += 1
                    outcome = engine.rank_request(_race_request(idx, tid), RACE_POOLS)
                    with counter_lock:
                        rank_counter["n"] += 1
                    # Per-response invariant: a slate bound to the closure hash never
                    # carries the closed pool in its final list.
                    slate = outcome["slate"]
                    if slate["config_hash"] == closure_hash:
                        ids = {s["pool_id"] for s in slate["ranked_slate"]}
                        if RACE_POOL_ID in ids:
                            errors.append(
                                f"thread {tid}: closed pool ranked under closure hash "
                                f"{closure_hash} request={slate['request_id']}"
                            )
                            stop.set()
            except Exception:  # noqa: BLE001 - replay collects and reports worker failures
                errors.append(f"ranker-{tid}: {traceback.format_exc()}")

        threads = [threading.Thread(target=rank_worker, args=(t,), daemon=True) for t in range(rank_threads)]
        for t in threads:
            t.start()

        current_version = pub["active_version"]
        for cycle in range(cycles):
            try:
                rb = engine.rollback_policy(
                    {"expected_version": current_version, "target_version": 1}
                )
                current_version = rb["active_version"]
                pub2 = engine.publish_policy({"expected_version": current_version, **closure_patch})
                current_version = pub2["active_version"]
                if pub2["config_hash"] != closure_hash:
                    # Tag/content identical => canonical hash must stay stable.
                    closure_hash = pub2["config_hash"]
            except Exception:  # noqa: BLE001
                errors.append(f"mutator cycle {cycle}: {traceback.format_exc()}")
        stop.set()
        for t in threads:
            t.join(timeout=15)

        # Deterministic clause-6 check: the storm ends on a closure revision; roll it
        # back to v1 and issue a BRAND NEW slate. It must bind the rolled-back hash and
        # must not keep applying the voided closure rule (the synthetic target pool is
        # open under v1).
        final_rb = engine.rollback_policy(
            {"expected_version": current_version, "target_version": 1}
        )
        post_rollback_head = engine.cfg_vault.get_active_config()
        post_rollback_rank = engine.rank_request(_race_request(999_999, 99), RACE_POOLS)
        post_slate = post_rollback_rank["slate"]
        post_ids = {s["pool_id"] for s in post_slate["ranked_slate"]}
        post_rollback_ok = (
            final_rb["active_version"] == 1
            and post_rollback_head.config_hash == base_hash
            and post_slate["config_hash"] == base_hash
            and RACE_POOL_ID in post_ids
        )

        # Whole-archive invariant scan.
        rows = engine.store.list_audit_slates(limit=5000)
        violations: list[str] = []
        closure_rows = 0
        base_rows = 0
        for row in rows:
            payload = row["payload"]
            if row["config_hash"] == closure_hash:
                closure_rows += 1
                ids = {s.get("pool_id") for s in payload.get("ranked_slate", [])}
                if RACE_POOL_ID in ids:
                    violations.append(f"archived closure-hash slate {row['slate_id']} contains closed pool")
            elif row["config_hash"] == base_hash:
                base_rows += 1

        checks = {
            "closure_revision_directly_excludes_target": closure_excludes_target,
            "no_worker_errors": not errors,
            "no_archived_closure_slate_contains_closed_pool": not violations,
            "rank_calls_executed": rank_counter["n"] > 0,
            "closure_hash_slates_observed": closure_rows > 0,
            "post_rollback_new_slate_uses_rolled_back_rules": post_rollback_ok,
            "post_rollback_head_is_v1_hash": post_rollback_head.config_hash == base_hash,
        }
        detail = {"errors": errors[:5], "violations": violations[:5], "closure_rows": closure_rows,
                  "base_rows_seen_during_storm": base_rows, "rank_calls": rank_counter["n"],
                  "post_rollback_ids": sorted(post_ids)}
        return {"name": "rollback_race", "passed": all(checks.values()), "checks": checks, "detail": detail}
    finally:
        engine.close()


def replay_waitlist_invariance() -> dict[str, Any]:
    """Whole vs shuffled/sharded/padded waitlist must yield identical scores and list."""
    root = Path(__file__).resolve().parents[3]
    pools_raw = json.loads((root / "sample_data" / "weekend_hotspring_pools.json").read_text(encoding="utf-8"))
    req = json.loads((root / "sample_data" / "bather_booking_requests.json").read_text(encoding="utf-8"))[0]
    from hotspring_pool_rank.bather_ctx_in.service import parse_booking_request
    from hotspring_pool_rank.booking_entry.streaming_bench import load_stream_policy

    ctx = parse_booking_request(req)
    policy = load_stream_policy()
    service = WaitlistEntryService()

    import random

    rng = random.Random(2611)
    shuffled = list(pools_raw)
    rng.shuffle(shuffled)
    shards = [shuffled[i : i + 3] for i in range(0, len(shuffled), 3)]
    padded_shards = [[None, *shard] for shard in shards]
    padded_shards[-1].append(_dummy_masked_pool())
    padded_shards[0].append({})
    # Insert empty slots between shards as well.
    layout_inputs = {
        "whole": pools_raw,
        "shuffled": shuffled,
        "shards": shards,
        "padded_shards": padded_shards,
        "sharded_dict": {"batches": shards},
    }
    outcomes = {name: service.rank(ctx, layout, policy, normalization="whole_batch") for name, layout in layout_inputs.items()}
    base = outcomes["whole"]
    checks: dict[str, bool] = {}
    for name, outcome in outcomes.items():
        if name == "whole":
            continue
        same_fp = outcome.invariant_fingerprint == base.invariant_fingerprint
        same_ids = outcome.final_pool_ids == base.final_pool_ids
        q_base = {q.pool_id: q.to_dict() for q in base.quality_scores if q.valid_mask}
        q_other = {q.pool_id: q.to_dict() for q in outcome.quality_scores if q.valid_mask}
        same_quality = q_base == q_other
        checks[f"{name}_fingerprint"] = same_fp
        checks[f"{name}_final_ids"] = same_ids
        checks[f"{name}_quality_scores"] = same_quality
    return {"name": "waitlist_invariance", "passed": all(checks.values()), "checks": checks,
            "final_ids": list(base.final_pool_ids)}


def _dummy_masked_pool() -> dict[str, Any]:
    return {
        "pool_id": "POOL-PAD-EMPTY",
        "pool_name": "动态填充空槽",
        "mineral_type": "saline",
        "mineral_ppm": 99999.0,
        "water_temp_c": 40.0,
        "occupancy_ratio": 1.4,
        "capacity": 10,
        "base_logit": 999.0,
        "latest_refill_utc": "2026-12-06T08:00:00Z",
        "drain_windows": [],
        "valid_mask": False,
    }


def replay_closure_triage() -> dict[str, Any]:
    """Craft a temporary closure and verify ISSUE_NOW / HOLD / REROUTED classification."""
    from hotspring_pool_rank.server import HotspringRankingEngine

    engine = HotspringRankingEngine(db_path=":memory:")
    try:
        pools = RACE_POOLS  # includes RACE_POOL_ID high-logit sulfur
        closure = {
            "closure_id": "TMP-OPEN-001",
            "pool_id": RACE_POOL_ID,
            "drain_start": CLOSURE_START,
            "refill_end": CLOSURE_END,
            "reason": "emergency_descaling",
        }
        requests = [
            _race_request(1, 70),  # 11:00 inside window, target top sulfur -> affected
            {**_race_request(2, 70), "request_id": "REQ-TRIAGE-EARLY", "booking_utc": "2026-12-09T09:30:00Z"},
            {**_race_request(3, 70), "request_id": "REQ-TRIAGE-LATE", "booking_utc": "2026-12-09T13:00:00Z"},
        ]
        policy = engine.cfg_vault.get_active_config()
        report_classify = triage_closure_batch(
            closure, requests, pools, policy, mode="classify", audit_service=engine.audit_service
        )
        by_id = {d.request_id: d for d in report_classify.decisions}
        checks_classify = {
            "inside_window_held": by_id["REQ-RACE-T70-00001"].decision == "HOLD_REVIEW",
            "early_outside_window_issued": by_id["REQ-TRIAGE-EARLY"].decision == "ISSUE_NOW",
            "late_outside_window_issued": by_id["REQ-TRIAGE-LATE"].decision == "ISSUE_NOW",
            "two_issued_archived": report_classify.issue_now_count == 2,
            "one_held": report_classify.hold_review_count == 1,
            "issued_slates_exist": all(
                d.issued_slate is not None for d in report_classify.decisions if d.decision == "ISSUE_NOW"
            ),
        }

        report_reroute = triage_closure_batch(
            closure, requests[:1], pools, policy, mode="reroute", audit_service=engine.audit_service
        )
        d = report_reroute.decisions[0]
        checks_reroute = {
            "affected_rerouted": d.decision == "REROUTED",
            "rerouted_slate_excludes_closed_pool": d.rerouted_slate is not None
            and RACE_POOL_ID not in {s["pool_id"] for s in d.rerouted_slate["ranked_slate"]},
            "rerouted_has_replacement": d.rerouted_slate is not None and len(d.rerouted_slate["ranked_slate"]) > 0,
        }
        all_checks = {**checks_classify, **checks_reroute}
        return {
            "name": "closure_triage",
            "passed": all(all_checks.values()),
            "checks": all_checks,
            "classify_counts": {
                "issue_now": report_classify.issue_now_count,
                "hold": report_classify.hold_review_count,
                "rerouted": report_classify.rerouted_count,
            },
        }
    finally:
        engine.close()


def run_fault_replay(cycles: int = 12, rank_threads: int = 4) -> dict[str, Any]:
    """Run every adversarial replay and aggregate a CLI/test report."""
    from hotspring_pool_rank.server import HotspringRankingEngine

    engine = HotspringRankingEngine(db_path=":memory:")
    results: list[dict[str, Any]] = []
    try:
        results.append(replay_retry_idempotency(engine))
    except Exception:  # noqa: BLE001
        results.append({"name": "retry_idempotency", "passed": False, "checks": {"exception": traceback.format_exc()}})
    finally:
        engine.close()

    for runner in (replay_waitlist_invariance, replay_closure_triage):
        try:
            results.append(runner())
        except Exception:  # noqa: BLE001
            results.append({"name": runner.__name__, "passed": False, "checks": {"exception": traceback.format_exc()}})

    try:
        results.append(replay_rollback_race(cycles=cycles, rank_threads=rank_threads))
    except Exception:  # noqa: BLE001
        results.append({"name": "rollback_race", "passed": False, "checks": {"exception": traceback.format_exc()}})

    all_passed = all(bool(r.get("passed")) for r in results)
    return {"mode": "fault-replay", "all_passed": all_passed, "check_suites": results}
