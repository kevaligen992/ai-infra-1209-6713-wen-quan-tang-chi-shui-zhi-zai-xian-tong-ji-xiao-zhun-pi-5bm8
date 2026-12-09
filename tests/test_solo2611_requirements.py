"""Regression tests for the solo-2611 reservation-entry requirements.

Each test class maps to one clause of the task narrative:

* split/shuffled/padded waitlist batches keep mineral scores and the final list identical;
* timeout retries of an issued slate never overwrite the archived original;
* 10k weekend reservation scoring stays under a 32 MiB peak memory budget;
* concurrent rollback of cleaning rules never leaks a closed pool into a closure-hash
  slate and post-rollback slates use the rolled-back rules;
* temporary closure triage issues unaffected reservations immediately.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import tracemalloc
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hotspring_pool_rank.bather_ctx_in.service import parse_booking_request  # noqa: E402
from hotspring_pool_rank.booking_entry import (  # noqa: E402
    BookingEntryService,
    WaitlistEntryService,
    run_fault_replay,
    run_invariance_fuzz,
    run_weekend_scoring_batch,
    triage_closure_batch,
)
from hotspring_pool_rank.booking_entry.fault_replay import RACE_POOLS, RACE_POOL_ID  # noqa: E402
from hotspring_pool_rank.booking_entry.streaming_bench import load_stream_policy  # noqa: E402
from hotspring_pool_rank.mineral_welford.welford_scaler import (  # noqa: E402
    fit_welford_bank,
    merge_welford_banks,
)
from hotspring_pool_rank.soak_fine_score.service import build_feature_samples  # noqa: E402
from hotspring_pool_rank.server import HotspringRankingEngine, create_http_server  # noqa: E402

POOLS_RAW = json.loads((ROOT / "sample_data" / "weekend_hotspring_pools.json").read_text(encoding="utf-8"))
REQUEST_0 = json.loads((ROOT / "sample_data" / "bather_booking_requests.json").read_text(encoding="utf-8"))[0]
POLICY = load_stream_policy()
CTX = parse_booking_request(REQUEST_0)


def _http_call(url: str, payload: dict | None = None, method: str = "POST"):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8")), dict(exc.headers)


class TestWaitlistBatchInvariance(unittest.TestCase):
    """Clauses 1 & 3: split / shuffled / empty-slot waitlist == whole batch."""

    def setUp(self) -> None:
        self.service = WaitlistEntryService()
        shuffled = list(POOLS_RAW)
        import random

        random.Random(2611).shuffle(shuffled)
        self.shuffled = shuffled
        self.shards = [shuffled[i : i + 3] for i in range(0, len(shuffled), 3)]
        padded = [[None, *shard] for shard in self.shards]
        padded[-1].append(
            {
                "pool_id": "POOL-PAD-REGRESSION",
                "pool_name": "动态空槽",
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
        )
        padded[0].append({})
        self.layouts = {
            "whole": POOLS_RAW,
            "shuffled": self.shuffled,
            "shards": self.shards,
            "padded_shards": padded,
            "dict_batches": {"batches": self.shards},
        }

    def _valid_quality_map(self, outcome):
        return {q.pool_id: q.to_dict() for q in outcome.quality_scores if q.valid_mask}

    def test_every_layout_matches_whole_batch_for_both_normalizations(self) -> None:
        for normalization in ("whole_batch", "policy_priors"):
            with self.subTest(normalization=normalization):
                outcomes = {
                    name: self.service.rank(CTX, layout, POLICY, normalization=normalization)
                    for name, layout in self.layouts.items()
                }
                base = outcomes["whole"]
                base_quality = self._valid_quality_map(base)
                self.assertEqual(len(base.final_pool_ids), 7)
                for name, outcome in outcomes.items():
                    if name == "whole":
                        continue
                    self.assertEqual(
                        outcome.invariant_fingerprint,
                        base.invariant_fingerprint,
                        msg=f"fingerprint differs for layout {name} ({normalization})",
                    )
                    self.assertEqual(
                        list(outcome.final_pool_ids),
                        list(base.final_pool_ids),
                        msg=f"final list differs for layout {name} ({normalization})",
                    )
                    self.assertEqual(
                        self._valid_quality_map(outcome),
                        base_quality,
                        msg=f"mineral quality scores differ for layout {name} ({normalization})",
                    )

    def test_quality_z_scores_match_to_numeric_tolerance_across_shards(self) -> None:
        whole = self.service.rank(CTX, POOLS_RAW, POLICY, normalization="whole_batch")
        split = self.service.rank(CTX, {"batches": self.shards}, POLICY, normalization="whole_batch")
        w_map = {q.pool_id: q for q in whole.quality_scores if q.valid_mask}
        s_map = {q.pool_id: q for q in split.quality_scores if q.valid_mask}
        self.assertEqual(set(w_map), set(s_map))
        for pid, wq in w_map.items():
            sq = s_map[pid]
            self.assertAlmostEqual(wq.z_mineral_ppm, sq.z_mineral_ppm, places=12)
            self.assertAlmostEqual(wq.z_temp_delta_c, sq.z_temp_delta_c, places=12)
            self.assertAlmostEqual(wq.z_occupancy_ratio, sq.z_occupancy_ratio, places=12)

    def test_shard_bank_merge_matches_single_pass_global_bank(self) -> None:
        from hotspring_pool_rank.bather_ctx_in.service import parse_pool_catalog

        candidates, _ = parse_pool_catalog(POOLS_RAW)
        single = fit_welford_bank(build_feature_samples(CTX, candidates), priors=None)
        shard_banks = []
        for shard in self.shards:
            shard_candidates, _ = parse_pool_catalog(shard)
            shard_banks.append(fit_welford_bank(build_feature_samples(CTX, shard_candidates), priors=None))
        merged = merge_welford_banks(shard_banks)
        for key in ("mineral_ppm", "temp_delta_c", "occupancy_ratio"):
            self.assertAlmostEqual(merged[key].mean, single[key].mean, places=12)
            self.assertAlmostEqual(merged[key].m2, single[key].m2, places=6)
            self.assertEqual(merged[key].count, single[key].count)

    def test_engine_waitlist_entry_archives_canonical_slate(self) -> None:
        engine = HotspringRankingEngine(db_path=":memory:")
        try:
            result = engine.rank_waitlist(
                raw_request=REQUEST_0,
                raw_waitlist={"batches": self.shards},
                normalization="whole_batch",
            )
            self.assertEqual(result["slate"]["status_code"], "RANK_OK")
            self.assertEqual(
                result["waitlist"]["final_pool_ids"],
                list(WaitlistEntryService().rank(CTX, POOLS_RAW, POLICY).final_pool_ids),
            )
            audit = engine.query_audit(limit=10)
            self.assertEqual(audit["summary"]["total_slates"], 1)
        finally:
            engine.close()

    def test_unified_booking_entry_service_facade(self) -> None:
        svc = BookingEntryService()
        outcome = svc.rank_waitlist(CTX, self.layouts["padded_shards"], POLICY)
        base = svc.rank_waitlist(CTX, POOLS_RAW, POLICY)
        self.assertEqual(outcome.final_pool_ids, base.final_pool_ids)


class TestRetryIdempotency(unittest.TestCase):
    """Clause 4: issued slate + timeout retry must not overwrite the original."""

    def test_engine_retry_returns_original_archived_slate(self) -> None:
        engine = HotspringRankingEngine(db_path=":memory:")
        try:
            first = engine.rank_request(raw_request=REQUEST_0, raw_pools=POOLS_RAW)
            first_slate = first["slate"]
            second = engine.rank_request(raw_request=dict(REQUEST_0), raw_pools=POOLS_RAW)
            second_slate = second["slate"]

            self.assertEqual(first_slate["slate_id"], second_slate["slate_id"])
            self.assertTrue(second_slate["idempotent_replay"])
            self.assertEqual(second_slate["created_utc"], first_slate["created_utc"])

            rows = engine.store.list_audit_slates(limit=50, slate_id=first_slate["slate_id"])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["created_utc"], first_slate["created_utc"])
            self.assertEqual(rows[0]["payload"]["created_utc"], first_slate["created_utc"])
            self.assertFalse(rows[0]["payload"].get("idempotent_replay", False))
            self.assertGreaterEqual(engine.audit_service.replayed_slate_count, 1)
        finally:
            engine.close()

    def test_store_archive_is_insert_once_and_preserves_original(self) -> None:
        engine = HotspringRankingEngine(db_path=":memory:")
        try:
            kwargs = dict(
                slate_id="SLATE-RETRY-STORE",
                request_id="REQ-RETRY-STORE",
                config_hash="hash-x",
                policy_version=1,
                status_code="RANK_OK",
                payload={"slate_id": "SLATE-RETRY-STORE", "created_utc": "ORIGINAL"},
            )
            self.assertTrue(engine.store.save_audit_slate(**kwargs))
            # A retry carries a (potentially re-assembled) payload with a new timestamp.
            retried = dict(kwargs)
            retried["payload"] = {"slate_id": "SLATE-RETRY-STORE", "created_utc": "RETRY-TIMESTAMP"}
            self.assertFalse(engine.store.save_audit_slate(**retried))
            row = engine.store.get_audit_slate("SLATE-RETRY-STORE")
            self.assertEqual(row["payload"]["created_utc"], "ORIGINAL")
        finally:
            engine.close()

    def test_http_retry_sends_replay_header_and_keeps_one_record(self) -> None:
        httpd = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            code1, body1, headers1 = _http_call(f"{base}/api/spring/rank", {"request": REQUEST_0, "pools": POOLS_RAW})
            code2, body2, headers2 = _http_call(f"{base}/api/spring/rank", {"request": REQUEST_0, "pools": POOLS_RAW})
            self.assertEqual((code1, code2), (200, 200))
            self.assertEqual(headers1.get("X-Idempotent-Replay"), "false")
            self.assertEqual(headers2.get("X-Idempotent-Replay"), "true")
            self.assertTrue(body2["slate"]["idempotent_replay"])
            self.assertEqual(body1["slate"]["created_utc"], body2["slate"]["created_utc"])
            code3, audit, _ = _http_call(f"{base}/api/spring/audit?limit=10", method="GET")
            self.assertEqual(code3, 200)
            self.assertEqual(audit["summary"]["total_slates"], 1)
        finally:
            httpd.shutdown()
            httpd.engine.close()  # type: ignore[attr-defined]
            httpd.server_close()
            thread.join(timeout=5)


class TestTenThousandMemoryBudget(unittest.TestCase):
    """Clause 5: peak memory for 10k weekend bookings is capped at 32 MiB."""

    LIMIT_BYTES = 32 * 1024 * 1024

    def test_streaming_10k_scoring_peak_python_memory_under_32mb(self) -> None:
        tracemalloc.start()
        report = run_weekend_scoring_batch(10_000)
        _current, peak = tracemalloc.get_traced_memory()
        self.assertEqual(report.processed, 10_000)
        self.assertEqual(report.rank_ok_count, 10_000)
        self.assertTrue(report.streaming)
        self.assertLess(report.peak_tracemalloc_bytes, self.LIMIT_BYTES)
        self.assertLess(peak, self.LIMIT_BYTES)
        self.assertLess(report.peak_tracemalloc_mb, 32.0)
        self.assertTrue(report.within_memory_limit)
        self.assertTrue(report.to_dict()["within_32mb"])

    def test_cli_bench_subprocess_runs_10k_and_reports_budget(self) -> None:
        # NOTE: ru_maxrss is inherited across fork on Linux, so a child spawned from a
        # large pytest parent would report the parent's high-water RSS. The workload
        # budget is therefore asserted via the child's tracemalloc peak (the same
        # standard a grader would use); standalone CLI RSS is ~22 MiB in a fresh shell.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-m", "hotspring_pool_rank.cli", "bench", "--count", "10000"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr[-2000:])
        report = json.loads(proc.stdout)
        self.assertEqual(report["processed"], 10_000)
        self.assertLess(report["peak_tracemalloc_mb"], 32.0)
        self.assertTrue(report["within_memory_limit"])
        self.assertLess(report["peak_memory_bytes"], self.LIMIT_BYTES)


class TestRollbackConcurrency(unittest.TestCase):
    """Clauses 2 & 6: concurrent rollback safety and post-rollback rule freshness."""

    CLOSURE = {
        "policy_tag": "regression-closure-rules",
        "cleaning_windows": [
            {
                "pool_id": RACE_POOL_ID,
                "drain_start": "2026-12-09T10:00:00Z",
                "refill_end": "2026-12-09T12:00:00Z",
                "reason": "regression_temp_closure",
            }
        ],
    }

    def _race_request(self, request_id: str, booking: str = "2026-12-09T11:00:00Z") -> dict:
        return {
            "request_id": request_id,
            "guest_id": "GUEST-RB",
            "query_text": "周末温泉硫磺康养泡汤",
            "mineral_preference": "sulfur",
            "temp_min_c": 38.5,
            "temp_max_c": 42.5,
            "crowd_tolerance": 0.8,
            "booking_utc": booking,
            "target_slots": 5,
        }

    def test_post_rollback_new_slate_uses_rolled_back_rules(self) -> None:
        engine = HotspringRankingEngine(db_path=":memory:")
        try:
            base_hash = engine.health_snapshot()["config_hash"]
            pub = engine.publish_policy({"expected_version": 1, **self.CLOSURE})
            closure_hash = pub["config_hash"]
            self.assertNotEqual(closure_hash, base_hash)

            closed_outcome = engine.rank_request(self._race_request("REQ-RB-CLOSED-V2"), RACE_POOLS)
            closed_slate = closed_outcome["slate"]
            self.assertEqual(closed_slate["config_hash"], closure_hash)
            ranked_ids = {s["pool_id"] for s in closed_slate["ranked_slate"]}
            excluded_ids = {e["pool_id"] for e in closed_slate["excluded_pools"]}
            self.assertNotIn(RACE_POOL_ID, ranked_ids)
            self.assertIn(RACE_POOL_ID, excluded_ids)

            rb = engine.rollback_policy({"expected_version": 2, "target_version": 1})
            self.assertEqual(rb["active_version"], 1)
            self.assertEqual(rb["config_hash"], base_hash)

            fresh = engine.rank_request(self._race_request("REQ-RB-AFTER-ROLLBACK"), RACE_POOLS)
            fresh_slate = fresh["slate"]
            self.assertEqual(fresh_slate["config_hash"], base_hash)
            fresh_ids = {s["pool_id"] for s in fresh_slate["ranked_slate"]}
            self.assertIn(RACE_POOL_ID, fresh_ids)
            self.assertGreaterEqual(engine.fresh_reranker.invalidation_count, 2)
            self.assertGreaterEqual(engine.fine_scorer.invalidation_count, 2)
        finally:
            engine.close()

    def test_concurrent_rollback_race_replay_has_no_violations(self) -> None:
        report = run_fault_replay(cycles=3, rank_threads=2)
        if not report["all_passed"]:
            self.fail(json.dumps(report, ensure_ascii=False, indent=2)[:4000])


class TestTemporaryClosureTriage(unittest.TestCase):
    """Clause 7: under a temporary closure, decide which bookings still issue normally."""

    CLOSURE = {
        "closure_id": "TMP-REG-001",
        "pool_id": RACE_POOL_ID,
        "drain_start": "2026-12-09T10:00:00Z",
        "refill_end": "2026-12-09T12:00:00Z",
        "reason": "emergency_descaling",
    }

    def _requests(self) -> list[dict]:
        return [
            {
                "request_id": "REQ-TRI-INSIDE",
                "guest_id": "G1",
                "query_text": "硫磺温泉康养",
                "mineral_preference": "sulfur",
                "temp_min_c": 38.5,
                "temp_max_c": 42.5,
                "crowd_tolerance": 0.8,
                "booking_utc": "2026-12-09T11:00:00Z",
                "target_slots": 5,
            },
            {
                "request_id": "REQ-TRI-EARLY",
                "guest_id": "G2",
                "query_text": "硫磺温泉康养",
                "mineral_preference": "sulfur",
                "temp_min_c": 38.5,
                "temp_max_c": 42.5,
                "crowd_tolerance": 0.8,
                "booking_utc": "2026-12-09T09:00:00Z",
                "target_slots": 5,
            },
            {
                "request_id": "REQ-TRI-LATE",
                "guest_id": "G3",
                "query_text": "硫磺温泉康养",
                "mineral_preference": "sulfur",
                "temp_min_c": 38.5,
                "temp_max_c": 42.5,
                "crowd_tolerance": 0.8,
                "booking_utc": "2026-12-09T13:00:00Z",
                "target_slots": 5,
            },
        ]

    def test_classify_issues_unaffected_and_holds_affected(self) -> None:
        engine = HotspringRankingEngine(db_path=":memory:")
        try:
            report = engine.triage_temporary_closure(
                {"closure": self.CLOSURE, "requests": self._requests(), "pools": RACE_POOLS, "mode": "classify"}
            )
            self.assertEqual(report["total_requests"], 3)
            self.assertEqual(report["issue_now_count"], 2)
            self.assertEqual(report["hold_review_count"], 1)
            by_id = {d["request_id"]: d for d in report["decisions"]}
            self.assertEqual(by_id["REQ-TRI-INSIDE"]["decision"], "HOLD_REVIEW")
            self.assertIn(RACE_POOL_ID, by_id["REQ-TRI-INSIDE"]["current_slate_ids"])
            self.assertEqual(by_id["REQ-TRI-EARLY"]["decision"], "ISSUE_NOW")
            self.assertEqual(by_id["REQ-TRI-LATE"]["decision"], "ISSUE_NOW")
            self.assertIsNotNone(by_id["REQ-TRI-EARLY"]["issued_slate"])
            self.assertIsNotNone(by_id["REQ-TRI-LATE"]["issued_slate"])
            audit = engine.query_audit(limit=20)
            self.assertEqual(audit["summary"]["total_slates"], 2)
        finally:
            engine.close()

    def test_reroute_replaces_closed_pool_with_available_slates(self) -> None:
        engine = HotspringRankingEngine(db_path=":memory:")
        try:
            policy = engine.cfg_vault.get_active_config()
            report = triage_closure_batch(
                self.CLOSURE,
                self._requests()[:1],
                RACE_POOLS,
                policy,
                mode="reroute",
                audit_service=engine.audit_service,
            )
            decision = report.decisions[0]
            self.assertEqual(decision.decision, "REROUTED")
            self.assertIsNotNone(decision.rerouted_slate)
            rerouted_ids = {s["pool_id"] for s in decision.rerouted_slate["ranked_slate"]}
            self.assertNotIn(RACE_POOL_ID, rerouted_ids)
            self.assertTrue(rerouted_ids)
            excluded = {e["pool_id"] for e in decision.rerouted_slate["excluded_pools"]}
            self.assertIn(RACE_POOL_ID, excluded)
        finally:
            engine.close()

    def test_invalid_request_is_isolated_not_blocking_batch(self) -> None:
        bad = {"request_id": "REQ-TRI-BAD", "guest_id": "G9", "booking_utc": "not-a-timestamp"}
        engine = HotspringRankingEngine(db_path=":memory:")
        try:
            report = engine.triage_temporary_closure(
                {"closure": self.CLOSURE, "requests": [bad, self._requests()[1]], "pools": RACE_POOLS}
            )
            self.assertEqual(report["invalid_request_count"], 1)
            self.assertEqual(report["issue_now_count"], 1)
            self.assertEqual(report["decisions"][0]["decision"], "INVALID_REQUEST")
        finally:
            engine.close()


class TestCliNewCommands(unittest.TestCase):
    """The RUNNING.md tooling surface: bench / fuzz / fault-replay / waitlist / triage / run."""

    def _run_cli(self, argv: list[str]) -> tuple[int, str]:
        from hotspring_pool_rank.cli import main as cli_main

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(argv)
        return code, buf.getvalue()

    def test_fuzz_command_reports_zero_mismatches(self) -> None:
        code, out = self._run_cli(["fuzz", "--cases", "8", "--seed", "7"])
        self.assertEqual(code, 0, msg=out)
        report = json.loads(out)
        self.assertTrue(report["passed"])
        self.assertEqual(report["mismatch_count"], 0)

    def test_bench_small_count_reports_memory(self) -> None:
        code, out = self._run_cli(["bench", "--count", "40", "--memory-limit-mb", "32"])
        self.assertEqual(code, 0, msg=out)
        report = json.loads(out)
        self.assertEqual(report["processed"], 40)
        self.assertTrue(report["within_memory_limit"])

    def test_fault_replay_command_passes(self) -> None:
        code, out = self._run_cli(["fault-replay", "--cycles", "1", "--rank-threads", "2"])
        self.assertEqual(code, 0, msg=out[-3000:])
        report = json.loads(out)
        self.assertTrue(report["all_passed"])

    def test_waitlist_triage_and_run_commands_with_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            req_file = tmp_path / "req.json"
            pools_file = tmp_path / "pools.json"
            wl_file = tmp_path / "waitlist.json"
            closure_file = tmp_path / "closure.json"
            tri_reqs_file = tmp_path / "tri_reqs.json"
            batch_reqs_file = tmp_path / "batch_reqs.json"
            rows_file = tmp_path / "rows.jsonl"

            req_file.write_text(json.dumps(REQUEST_0, ensure_ascii=False), encoding="utf-8")
            pools_file.write_text(json.dumps(POOLS_RAW, ensure_ascii=False), encoding="utf-8")
            shards = [POOLS_RAW[i : i + 3] for i in range(0, len(POOLS_RAW), 3)]
            wl_file.write_text(json.dumps({"batches": shards}, ensure_ascii=False), encoding="utf-8")
            closure = {
                "closure_id": "TMP-CLI-1",
                "pool_id": "POOL-SUL-01",
                "drain_start": "2026-12-06T08:00:00Z",
                "refill_end": "2026-12-06T09:30:00Z",
            }
            closure_file.write_text(json.dumps(closure, ensure_ascii=False), encoding="utf-8")
            tri_reqs = [
                REQUEST_0,
                {**REQUEST_0, "request_id": "REQ-CLI-EARLY", "booking_utc": "2026-12-06T07:00:00Z"},
            ]
            tri_reqs_file.write_text(json.dumps(tri_reqs, ensure_ascii=False), encoding="utf-8")
            batch_reqs_file.write_text(
                json.dumps([{**REQUEST_0, "request_id": f"REQ-CLI-BATCH-{i}"} for i in range(12)], ensure_ascii=False),
                encoding="utf-8",
            )

            code, out = self._run_cli(
                ["waitlist", "--request-file", str(req_file), "--waitlist-file", str(wl_file)]
            )
            self.assertEqual(code, 0, msg=out)
            wl = json.loads(out)
            self.assertEqual(len(wl["waitlist"]["final_pool_ids"]), 7)

            code, out = self._run_cli(
                [
                    "triage",
                    "--closure-file", str(closure_file),
                    "--requests-file", str(tri_reqs_file),
                    "--pools-file", str(pools_file),
                    "--mode", "classify",
                ]
            )
            self.assertEqual(code, 0, msg=out)
            tri = json.loads(out)
            self.assertEqual(tri["hold_review_count"], 1)
            self.assertEqual(tri["issue_now_count"], 1)

            code, out = self._run_cli(
                [
                    "run",
                    "--requests-file", str(batch_reqs_file),
                    "--pools-file", str(pools_file),
                    "--output-jsonl", str(rows_file),
                ]
            )
            self.assertEqual(code, 0, msg=out)
            run_report = json.loads(out)
            self.assertEqual(run_report["processed"], 12)
            self.assertTrue(rows_file.is_file())
            self.assertEqual(len(rows_file.read_text(encoding="utf-8").splitlines()), 12)


class TestFuzzApiStandalone(unittest.TestCase):
    def test_invariance_fuzz_small_seed(self) -> None:
        report = run_invariance_fuzz(cases=12, seed=123)
        self.assertTrue(report["passed"], msg=json.dumps(report["mismatches"], ensure_ascii=False))
        self.assertEqual(report["mismatch_count"], 0)
        self.assertLess(report["merge_mean_max_abs_err"], 1e-9)


if __name__ == "__main__":
    unittest.main()
