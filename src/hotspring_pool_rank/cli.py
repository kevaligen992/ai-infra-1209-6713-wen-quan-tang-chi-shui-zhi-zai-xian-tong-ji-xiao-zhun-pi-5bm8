"""Structured CLI entrypoint for hotspring pool ranking, policy lifecycle, and audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from hotspring_pool_rank.bather_ctx_in import BatherInputError
from hotspring_pool_rank.core import OptimisticLockError
from hotspring_pool_rank.server import HotspringRankingEngine
from hotspring_pool_rank.spring_cfg_vault import PolicyValidationError


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_demo_scenario(db_path: str = ":memory:") -> dict[str, Any]:
    """Run normal weekend traveler hotspring ranking across sample catalog."""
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "demo":
            result = run_demo_scenario(db_path=args.db)
        elif args.command == "degraded":
            result = run_degraded_scenario(db_path=args.db)
        elif args.command == "rank":
            engine = HotspringRankingEngine(db_path=args.db)
            try:
                req_data = _load_json(args.request_file)
                pools_data = _load_json(args.pools_file)
                result = engine.rank_request(raw_request=req_data, raw_pools=pools_data)
            finally:
                engine.close()
        elif args.command == "publish":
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
        return 0
    except (BatherInputError, PolicyValidationError, OptimisticLockError, OSError, json.JSONDecodeError) as exc:
        err = {"error_code": getattr(exc, "error_code", "ERR_CLI_EXECUTION"), "message": str(exc)}
        print(json.dumps(err, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
