"""End-to-end integration tests across CLI, HTTP server, sample data, and cross-module state."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from hotspring_pool_rank.cli import main as cli_main
from hotspring_pool_rank.cli import run_degraded_scenario, run_demo_scenario
from hotspring_pool_rank.server import HotspringRankingEngine, create_http_server


class TestEndToEndHotspringRanking(unittest.TestCase):
    def _root(self) -> Path:
        return Path(__file__).resolve().parents[1]

    def _http_call(self, url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_demo_sample_data_produces_non_consecutive_freshness_ranked_slate(self) -> None:
        out = run_demo_scenario(":memory:")
        self.assertEqual(out["mode"], "demo")
        self.assertEqual(len(out["ranked_batches"]), 2)
        first_slate = out["ranked_batches"][0]["slate"]
        self.assertEqual(first_slate["status_code"], "RANK_OK")
        self.assertEqual(first_slate["consecutive_mineral_violations"], 0)
        self.assertGreaterEqual(len(first_slate["ranked_slate"]), 4)
        # POOL-RAD-01 is in [09:00Z, 11:30Z) for REQ-WKND-002 (08:30Z? No, 08:30Z is before 09:00Z;
        # verify excluded_pools works when booking falls in cleaning window).
        second_slate = out["ranked_batches"][1]["slate"]
        self.assertEqual(second_slate["consecutive_mineral_violations"], 0)

    def test_degraded_scenario_handles_ood_extreme_logits_boundary_and_stale_lock(self) -> None:
        out = run_degraded_scenario(":memory:")
        self.assertEqual(out["ood_outcome"]["status_code"], "OOD_REJECTED")
        self.assertEqual(out["ood_outcome"]["ood_reason"], "OOD_NON_SPA_REJECTED")

        ext = out["extreme_and_boundary_outcome"]
        self.assertEqual(ext["status_code"], "RANK_OK")
        self.assertEqual(ext["decimal_prob_sum"], "1.00000000")
        excluded_ids = {item["pool_id"] for item in ext["excluded_pools"]}
        ranked_ids = {item["pool_id"] for item in ext["ranked_slate"]}
        self.assertIn("POOL-EXT-03", excluded_ids)
        self.assertIn("POOL-EXT-04", ranked_ids)

        self.assertTrue(out["stale_policy_guard"]["rejected"])
        self.assertEqual(out["stale_policy_guard"]["error_code"], "ERR_STALE_POLICY_VERSION")

    def test_cross_module_policy_publish_and_rollback_propagates_config_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "e2e.sqlite3"
            pools = json.loads((self._root() / "sample_data" / "weekend_hotspring_pools.json").read_text(encoding="utf-8"))
            reqs = json.loads((self._root() / "sample_data" / "bather_booking_requests.json").read_text(encoding="utf-8"))

            engine = HotspringRankingEngine(db_path=db_path)
            r1 = engine.rank_request(reqs[0], pools)
            h1 = r1["slate"]["config_hash"]
            # Warm caches on v1
            _ = engine.rank_request(reqs[0], pools)
            _ = engine.query_audit(limit=10)

            pub = engine.publish_policy(
                {
                    "expected_version": 1,
                    "policy_tag": "high-freshness-v2",
                    "freshness": {"decay_half_life_hours": 3.0, "freshness_blend_alpha": 0.65},
                }
            )
            self.assertEqual(pub["active_version"], 2)
            self.assertNotEqual(pub["config_hash"], h1)
            self.assertEqual(engine.fine_scorer.invalidation_count, 1)
            self.assertEqual(engine.fresh_reranker.invalidation_count, 1)
            self.assertEqual(engine.audit_service.invalidation_count, 1)

            r2 = engine.rank_request(reqs[0], pools)
            self.assertEqual(r2["slate"]["config_hash"], pub["config_hash"])
            self.assertFalse(r2["fine_scoring"]["cache_hit"])

            rb = engine.rollback_policy({"expected_version": 2, "target_version": 1})
            self.assertEqual(rb["active_version"], 1)
            self.assertEqual(rb["config_hash"], h1)
            engine.close()

    def test_http_server_roundtrip_and_400_409_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            httpd = create_http_server(host="127.0.0.1", port=0, db_path=Path(tmp) / "http.sqlite3")
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                code, health = self._http_call(f"{base}/healthz")
                self.assertEqual(code, 200)
                self.assertEqual(health["status"], "ok")

                code, routes = self._http_call(f"{base}/routes")
                self.assertEqual(code, 200)
                self.assertGreaterEqual(len(routes["routes"]), 6)

                pools = json.loads((self._root() / "sample_data" / "weekend_hotspring_pools.json").read_text(encoding="utf-8"))
                reqs = json.loads((self._root() / "sample_data" / "bather_booking_requests.json").read_text(encoding="utf-8"))
                code, rank_resp = self._http_call(
                    f"{base}/api/spring/rank",
                    method="POST",
                    payload={"request": reqs[0], "pools": pools},
                )
                self.assertEqual(code, 200)
                self.assertEqual(rank_resp["slate"]["status_code"], "RANK_OK")

                code, bad_resp = self._http_call(
                    f"{base}/api/spring/rank",
                    method="POST",
                    payload={"request": {"request_id": "BAD"}, "pools": []},
                )
                self.assertEqual(code, 400)
                self.assertIn("error_code", bad_resp)

                code, pub_ok = self._http_call(
                    f"{base}/api/spring/policy/publish",
                    method="POST",
                    payload={"expected_version": 1, "policy_tag": "http-v2", "calibration": {"temperature": 1.4}},
                )
                self.assertEqual(code, 200)
                self.assertEqual(pub_ok["active_version"], 2)

                code, stale_resp = self._http_call(
                    f"{base}/api/spring/policy/publish",
                    method="POST",
                    payload={"expected_version": 1, "policy_tag": "stale", "calibration": {"temperature": 1.9}},
                )
                self.assertEqual(code, 409)
                self.assertEqual(stale_resp["error_code"], "ERR_STALE_POLICY_VERSION")

                code, rb_ok = self._http_call(
                    f"{base}/api/spring/policy/rollback",
                    method="POST",
                    payload={"expected_version": 2, "target_version": 1},
                )
                self.assertEqual(code, 200)
                self.assertEqual(rb_ok["active_version"], 1)

                code, audit_resp = self._http_call(f"{base}/api/spring/audit?limit=5")
                self.assertEqual(code, 200)
                self.assertEqual(audit_resp["summary"]["total_slates"], 1)
            finally:
                httpd.shutdown()
                httpd.engine.close()  # type: ignore[attr-defined]
                httpd.server_close()
                thread.join(timeout=2)

    def test_cli_subcommands_demo_degraded_and_audit_export(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli.sqlite3")
            export_path = Path(tmp) / "audit_out.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(cli_main(["demo", "--db", db]), 0)
                self.assertEqual(cli_main(["degraded", "--db", db]), 0)
                self.assertEqual(cli_main(["audit", "--db", db, "--export-path", str(export_path)]), 0)
            self.assertIn('"mode": "demo"', buf.getvalue())
            self.assertTrue(export_path.is_file())
            exported = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(exported["records"]), 3)

    def test_cli_publish_and_rollback_roundtrip(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli_policy.sqlite3")
            patch_file = Path(tmp) / "patch.json"
            patch_file.write_text(
                json.dumps({"freshness": {"decay_half_life_hours": 4.5}}),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(cli_main(["demo", "--db", db]), 0)
                self.assertEqual(
                    cli_main(["publish", "--policy-file", str(patch_file), "--expected-version", "1", "--db", db]),
                    0,
                )
                self.assertEqual(
                    cli_main(["rollback", "--expected-version", "2", "--target-version", "1", "--db", db]),
                    0,
                )
            self.assertIn('"action": "rollback"', buf.getvalue())


if __name__ == "__main__":
    unittest.main()
