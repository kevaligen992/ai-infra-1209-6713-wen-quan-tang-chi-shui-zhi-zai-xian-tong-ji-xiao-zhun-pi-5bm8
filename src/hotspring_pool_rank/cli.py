"""Structured CLI entrypoint for hotspring pool ranking, policy lifecycle, and audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from hotspring_pool_rank.bather_ctx_in import BatherInputError
from hotspring_pool_rank.booking_entry import BookingEntryError
from hotspring_pool_rank.core import OptimisticLockError
from hotspring_pool_rank.spring_cfg_vault import PolicyValidationError


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_json_or_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSON array file or a JSONL stream of request objects."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict):
            for key in ("requests", "batches", "items"):
                if isinstance(parsed.get(key), list):
                    return [item for item in parsed[key] if isinstance(item, dict)]
        return [parsed]
    except json.JSONDecodeError:
        rows: list[dict[str, Any]] = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows


def run_demo_scenario(db_path: str = ":memory:") -> dict[str, Any]:
    """Run normal weekend traveler hotspring ranking across sample catalog."""
    from hotspring_pool_rank.server import HotspringRankingEngine

    root = _project_root()
    pools = _load_json(root / "sample_data" / "weekend_hotspring_pools.json")
    requests = _load_json(root / "sample_data" / "bather_booking_requests.json")
    engine = HotspringRankingEngine(db_path=db_path)
    try:
        slates = [engine.rank_request(raw_request=req, raw_pools=pools) for req in requests]
        audit = engine.query_audit(limit=10)
        return {
            "mode": "demo",
            "health": engine.health_snapshot(),
            "ranked_batches": slates,
            "audit_summary": audit["summary"],
        }
    finally:
        engine.close()


def run_degraded_scenario(db_path: str = ":memory:") -> dict[str, Any]:
    """Run degraded/boundary scenarios through the exact production pipeline."""
    from hotspring_pool_rank.server import HotspringRankingEngine

    root = _project_root()
    degraded = _load_json(root / "sample_data" / "degraded_booking_batches.json")
    weekend_pools = _load_json(root / "sample_data" / "weekend_hotspring_pools.json")
    weekend_reqs = _load_json(root / "sample_data" / "bather_booking_requests.json")

    engine = HotspringRankingEngine(db_path=db_path)
    try:
        ood_outcome = engine.rank_request(
            raw_request=degraded["ood_non_spa_request"],
            raw_pools=weekend_pools,
        )
        extreme_req = dict(weekend_reqs[0])
        extreme_req["request_id"] = "REQ-DEGRADED-EXTREME"
        extreme_req["target_slots"] = 4
        extreme_outcome = engine.rank_request(
            raw_request=extreme_req,
            raw_pools=degraded["extreme_logit_and_constant_pools"],
        )
        stale_error: dict[str, Any] = {}
        try:
            engine.publish_policy(degraded["stale_policy_attempt"])
        except OptimisticLockError as exc:
            stale_error = {
                "rejected": True,
                "error_code": exc.error_code,
                "current_version": exc.current_version,
                "expected_version": exc.expected_version,
            }
        return {
            "mode": "degraded",
            "ood_outcome": ood_outcome["slate"],
            "extreme_and_boundary_outcome": extreme_outcome["slate"],
            "stale_policy_guard": stale_error,
        }
    finally:
        engine.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hotspring-pool-rank", description="Hotspring pool ranking CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run weekend hotspring ranking demo")
    p_demo.add_argument("--db", default=":memory:", help="SQLite DB path")

    p_deg = sub.add_parser("degraded", help="Run degraded OOD, extreme logit, and boundary checks")
    p_deg.add_argument("--db", default=":memory:", help="SQLite DB path")

    p_rank = sub.add_parser("rank", help="Rank pools from request and pool catalog JSON files")
    p_rank.add_argument("--request-file", required=True, help="Path to guest booking request JSON")
    p_rank.add_argument("--pools-file", required=True, help="Path to candidate pools JSON array")
    p_rank.add_argument("--db", default=":memory:", help="SQLite DB path")

    p_wl = sub.add_parser("waitlist", help="Rank a split/shuffled/padded waitlist entry (batch invariance)")
    p_wl.add_argument("--request-file", required=True, help="Path to guest booking request JSON")
    p_wl.add_argument(
        "--waitlist-file",
        required=True,
        help="Waitlist JSON: pool array, shard array, or {'batches': [[...], ...]}",
    )
    p_wl.add_argument(
        "--normalization",
        choices=["whole_batch", "policy_priors"],
        default="whole_batch",
        help="Mineral normalization statistics source",
    )
    p_wl.add_argument("--db", default=":memory:", help="SQLite DB path")

    p_run = sub.add_parser("run", help="Stream-score a JSON/JSONL batch of reservations against a pool catalog")
    p_run.add_argument("--requests-file", required=True, help="JSON array or JSONL of booking requests")
    p_run.add_argument("--pools-file", required=True, help="Path to candidate pools JSON array")
    p_run.add_argument("--output-jsonl", default=None, help="Optional compact per-row JSONL sink")
    p_run.add_argument("--memory-limit-mb", type=int, default=32, help="Peak Python memory budget in MiB")

    p_bench = sub.add_parser("bench", help="Memory-bounded 10k weekend reservation scoring benchmark")
    p_bench.add_argument("--count", "--requests", "-n", "--limit", dest="count", type=int, default=10_000,
                         help="Number of weekend reservations to score (default 10000)")
    p_bench.add_argument("--seed", type=int, default=2611, help="Deterministic workload seed")
    p_bench.add_argument("--memory-limit-mb", type=int, default=32, help="Peak memory ceiling in MiB")
    p_bench.add_argument("--output", default=None, help="Optional JSONL row sink path")
    p_bench.add_argument("--pools-file", default=None, help="Override pool catalog JSON")
    p_bench.add_argument("--policy-file", default=None, help="Override ranking policy JSON")
    p_bench.add_argument("--schedule-file", default=None, help="Override cleaning schedule JSON")

    p_fuzz = sub.add_parser("fuzz", help="Randomized split/shuffle/padding waitlist invariance fuzz")
    p_fuzz.add_argument("--cases", "--rounds", "--iterations", dest="cases", type=int, default=120,
                        help="Number of randomized cases")
    p_fuzz.add_argument("--seed", type=int, default=2611, help="RNG seed")

    p_fr = sub.add_parser(
        "fault-replay", aliases=["fault_replay"],
        help="Replay retry, rollback-race, invariance, and triage faults",
    )
    p_fr.add_argument("--cycles", type=int, default=12, help="Rollback/publish storm cycles")
    p_fr.add_argument("--rank-threads", type=int, default=4, help="Concurrent rank threads")

    p_tri = sub.add_parser("triage", help="Temporary closure batch triage (issue unaffected reservations now)")
    p_tri.add_argument("--closure-file", required=True, help="Temporary closure event JSON")
    p_tri.add_argument("--requests-file", required=True, help="JSON array or JSONL of booking requests")
    p_tri.add_argument("--pools-file", required=True, help="Path to candidate pools JSON array")
    p_tri.add_argument("--mode", choices=["classify", "reroute"], default="classify")
    p_tri.add_argument("--db", default=":memory:", help="SQLite DB path")

    p_pub = sub.add_parser("publish", help="Publish a new policy revision with optimistic locking")
    p_pub.add_argument("--policy-file", required=True, help="Path to policy patch JSON")
    p_pub.add_argument("--expected-version", type=int, required=True, help="Expected current active version")
    p_pub.add_argument("--policy-tag", default=None, help="Optional policy tag")
    p_pub.add_argument("--db", default=":memory:", help="SQLite DB path")

    p_rb = sub.add_parser("rollback", help="Roll back active policy to a prior version")
    p_rb.add_argument("--expected-version", type=int, required=True, help="Expected current active version")
    p_rb.add_argument("--target-version", type=int, required=True, help="Target archived version")
    p_rb.add_argument("--db", default=":memory:", help="SQLite DB path")

    p_aud = sub.add_parser("audit", help="Query or export archived ranking slates")
    p_aud.add_argument("--db", default=":memory:", help="SQLite DB path")
    p_aud.add_argument("--limit", type=int, default=20, help="Max records to return")
    p_aud.add_argument("--slate-id", default=None, help="Specific slate ID filter")
    p_aud.add_argument("--export-path", default=None, help="Optional atomic JSON export path")
    return parser


def _run_bench(args: argparse.Namespace) -> dict[str, Any]:
    from hotspring_pool_rank.booking_entry.streaming_bench import (
        load_stream_policy,
        load_bench_pools,
        run_weekend_scoring_batch,
    )

    policy = load_stream_policy(policy_path=args.policy_file, schedule_path=args.schedule_file)
    pools = load_bench_pools(args.pools_file) if args.pools_file else load_bench_pools()
    report = run_weekend_scoring_batch(
        request_count=args.count,
        seed=args.seed,
        policy=policy,
        pools=pools,
        output_path=args.output,
        memory_limit_mb=args.memory_limit_mb,
    )
    return report.to_dict()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    # Accept both `fault-replay` and `fault_replay` invocation styles.
    args.command = str(args.command).replace("_", "-")
    exit_code = 0
    try:
        if args.command == "demo":
            result = run_demo_scenario(db_path=args.db)
        elif args.command == "degraded":
            result = run_degraded_scenario(db_path=args.db)
        elif args.command == "rank":
            from hotspring_pool_rank.server import HotspringRankingEngine

            engine = HotspringRankingEngine(db_path=args.db)
            try:
                req_data = _load_json(args.request_file)
                pools_data = _load_json(args.pools_file)
                result = engine.rank_request(raw_request=req_data, raw_pools=pools_data)
            finally:
                engine.close()
        elif args.command == "waitlist":
            from hotspring_pool_rank.server import HotspringRankingEngine

            engine = HotspringRankingEngine(db_path=args.db)
            try:
                req_data = _load_json(args.request_file)
                waitlist_data = _load_json(args.waitlist_file)
                result = engine.rank_waitlist(
                    raw_request=req_data,
                    raw_waitlist=waitlist_data,
                    normalization=args.normalization,
                )
            finally:
                engine.close()
        elif args.command == "run":
            from hotspring_pool_rank.booking_entry.streaming_bench import (
                load_stream_policy,
                run_weekend_scoring_batch,
            )
            from hotspring_pool_rank.bather_ctx_in.service import parse_pool_catalog

            requests_data = _load_json_or_jsonl(args.requests_file)
            pools_raw = _load_json(args.pools_file)
            pools_candidates, _rejected = parse_pool_catalog(pools_raw)
            policy = load_stream_policy()
            result = run_weekend_scoring_batch(
                request_count=len(requests_data),
                policy=policy,
                pools=pools_candidates,
                requests=requests_data,
                output_path=args.output_jsonl,
                memory_limit_mb=args.memory_limit_mb,
            ).to_dict()
        elif args.command == "bench":
            result = _run_bench(args)
            if not result.get("within_memory_limit", True):
                exit_code = 3
        elif args.command == "fuzz":
            from hotspring_pool_rank.booking_entry.fuzz import run_invariance_fuzz

            result = run_invariance_fuzz(cases=args.cases, seed=args.seed)
            if not result.get("passed"):
                exit_code = 1
        elif args.command == "fault-replay":
            from hotspring_pool_rank.booking_entry.fault_replay import run_fault_replay

            result = run_fault_replay(cycles=args.cycles, rank_threads=args.rank_threads)
            if not result.get("all_passed"):
                exit_code = 1
        elif args.command == "triage":
            from hotspring_pool_rank.server import HotspringRankingEngine

            closure = _load_json(args.closure_file)
            requests_data = _load_json_or_jsonl(args.requests_file)
            pools_data = _load_json(args.pools_file)
            engine = HotspringRankingEngine(db_path=args.db)
            try:
                result = engine.triage_temporary_closure(
                    {
                        "closure": closure,
                        "requests": requests_data,
                        "pools": pools_data,
                        "mode": args.mode,
                    }
                )
            finally:
                engine.close()
        elif args.command == "publish":
            from hotspring_pool_rank.server import HotspringRankingEngine

            engine = HotspringRankingEngine(db_path=args.db)
            try:
                patch = _load_json(args.policy_file)
                result = engine.publish_policy(
                    {
                        "expected_version": args.expected_version,
                        "policy_tag": args.policy_tag,
                        "policy": patch,
                    }
                )
            finally:
                engine.close()
        elif args.command == "rollback":
            from hotspring_pool_rank.server import HotspringRankingEngine

            engine = HotspringRankingEngine(db_path=args.db)
            try:
                result = engine.rollback_policy(
                    {
                        "expected_version": args.expected_version,
                        "target_version": args.target_version,
                    }
                )
            finally:
                engine.close()
        elif args.command == "audit":
            from hotspring_pool_rank.server import HotspringRankingEngine

            engine = HotspringRankingEngine(db_path=args.db)
            try:
                if args.export_path:
                    policy = engine.cfg_vault.get_active_config()
                    result = engine.audit_service.export_audit_json(
                        export_path=args.export_path,
                        active_config_hash=policy.config_hash,
                        limit=args.limit,
                    )
                else:
                    result = engine.query_audit(limit=args.limit, slate_id=args.slate_id)
            finally:
                engine.close()
        else:
            parser.error(f"Unknown command {args.command}")
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return exit_code
    except (BatherInputError, BookingEntryError, PolicyValidationError, OptimisticLockError, OSError, json.JSONDecodeError, ValueError) as exc:
        err = {"error_code": getattr(exc, "error_code", "ERR_CLI_EXECUTION"), "message": str(exc)}
        print(json.dumps(err, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
