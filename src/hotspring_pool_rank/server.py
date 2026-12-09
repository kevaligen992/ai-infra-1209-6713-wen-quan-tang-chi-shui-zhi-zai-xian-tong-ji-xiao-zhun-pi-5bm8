"""Standard library ThreadingHTTPServer and ranking orchestration engine."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import parse_qs, urlparse

from hotspring_pool_rank.bather_ctx_in import BatherContextService, BatherInputError, parse_booking_request
from hotspring_pool_rank.bather_ctx_in.service import parse_pool_catalog
from hotspring_pool_rank.booking_entry import (
    BookingEntryError,
    ClosureTriageService,
    WaitlistEntryService,
    run_weekend_scoring_batch,
)
from hotspring_pool_rank.core import OptimisticLockError, SpringWalStore, StorageWriteError
from hotspring_pool_rank.refill_time_rerank import FreshnessRerankError, RefillTimeRerankService
from hotspring_pool_rank.soak_fine_score import FineScoringError, SoakFineScoreService
from hotspring_pool_rank.soak_rank_audit import AuditArchiveError, SoakRankAuditService
from hotspring_pool_rank.spring_cfg_vault import PolicyValidationError, SpringConfigVaultService
from hotspring_pool_rank.spring_div_mix import DiversityMixError, SpringDiversityService

ROUTE_TABLE: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active policy config_hash check"},
    {"method": "GET", "path": "/routes", "summary": "Supported HTTP endpoint inventory"},
    {"method": "POST", "path": "/api/spring/rank", "summary": "Execute fine-rank, diversity mix, and refill freshness rerank"},
    {"method": "POST", "path": "/api/spring/rank/waitlist", "summary": "Split/shuffled/padded waitlist entry with whole-batch mineral invariance"},
    {"method": "POST", "path": "/api/spring/rank/batch", "summary": "Memory-bounded streaming scoring for a batch of weekend reservations"},
    {"method": "POST", "path": "/api/spring/closure/triage", "summary": "Temporary closure triage: classify bookings that can still issue now"},
    {"method": "POST", "path": "/api/spring/policy/publish", "summary": "Optimistic-locked policy version publish"},
    {"method": "POST", "path": "/api/spring/policy/rollback", "summary": "Optimistic-locked policy version rollback"},
    {"method": "GET", "path": "/api/spring/audit", "summary": "Query archived ranked slates and diversity/freshness summary"},
]


class HotspringRankingEngine:
    """Coordinates all seven ranking subpackages and wires config_hash invalidation hooks."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
        schedule_path: str | Path | None = None,
    ) -> None:
        self.store = SpringWalStore(db_path=db_path)
        self.cfg_vault = SpringConfigVaultService(
            store=self.store,
            policy_path=policy_path,
            schedule_path=schedule_path,
        )
        self.bather_ctx = BatherContextService()
        self.fine_scorer = SoakFineScoreService()
        self.div_mixer = SpringDiversityService()
        self.fresh_reranker = RefillTimeRerankService()
        self.audit_service = SoakRankAuditService(store=self.store)
        self.waitlist_entry = WaitlistEntryService(
            div_service=self.div_mixer,
            rerank_service=self.fresh_reranker,
        )
        self.triage_service = ClosureTriageService(audit_service=self.audit_service)

        self.cfg_vault.register_stage_invalidator("soak_fine_score", self.fine_scorer.invalidate_on_config_change)
        self.cfg_vault.register_stage_invalidator("refill_time_rerank", self.fresh_reranker.invalidate_on_config_change)
        self.cfg_vault.register_stage_invalidator("soak_rank_audit", self.audit_service.invalidate_on_config_change)

    def health_snapshot(self) -> dict[str, Any]:
        policy = self.cfg_vault.get_active_config()
        return {
            "status": "ok",
            "service": "hotspring_pool_rank",
            "policy_version": policy.version,
            "policy_tag": policy.policy_tag,
            "config_hash": policy.config_hash,
            "storage_mode": self.store.storage_mode,
        }

    def rank_request(self, raw_request: dict[str, Any], raw_pools: list[dict[str, Any]]) -> dict[str, Any]:
        envelope = self.bather_ctx.ingest_envelope(raw_request=raw_request, raw_pools=raw_pools)
        policy = self.cfg_vault.get_active_config()
        fine_result = self.fine_scorer.score_single(
            context=envelope.context,
            pools=envelope.pools,
            policy=policy,
        )
        if fine_result.ood_rejected:
            bundle = self.audit_service.record_slate(
                policy=policy,
                fine_result=fine_result,
                diversity_result=None,
                rerank_result=None,
                rejected_inputs=envelope.rejected_pools,
                booking_utc_str=envelope.context.booking_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            return {
                "slate": bundle.to_dict(),
                "fine_scoring": fine_result.to_dict(),
                "diversity": None,
                "freshness_rerank": None,
            }

        diversity_result = self.div_mixer.apply_diversity(
            context=envelope.context,
            candidates=fine_result.candidates,
            mineral_shares=policy.mineral_shares,
            sliding_window_size=policy.sliding_window_size,
            max_consecutive_same=policy.max_consecutive_same_mineral,
            policy_target_slots=policy.target_slots,
        )
        rerank_result = self.fresh_reranker.rerank(
            context=envelope.context,
            pools=envelope.pools,
            mixed_entries=diversity_result.entries,
            policy=policy,
        )
        bundle = self.audit_service.record_slate(
            policy=policy,
            fine_result=fine_result,
            diversity_result=diversity_result,
            rerank_result=rerank_result,
            rejected_inputs=envelope.rejected_pools,
            booking_utc_str=rerank_result.booking_utc,
        )
        return {
            "slate": bundle.to_dict(),
            "fine_scoring": fine_result.to_dict(),
            "diversity": diversity_result.to_dict(),
            "freshness_rerank": rerank_result.to_dict(),
        }

    def publish_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict) or "expected_version" not in payload:
            raise PolicyValidationError("ERR_MISSING_EXPECTED_VERSION", "Payload must include expected_version.")
        expected_version = payload["expected_version"]
        policy_patch = payload.get("policy")
        if policy_patch is None:
            policy_patch = {
                k: v
                for k, v in payload.items()
                if k in {"weights", "calibration", "diversity", "freshness", "welford_priors", "cleaning_windows", "policy_tag"}
            }
        policy_tag = payload.get("policy_tag")
        receipt = self.cfg_vault.publish_policy(
            expected_version=expected_version,
            policy_patch=policy_patch,
            policy_tag=policy_tag,
        )
        return receipt.to_dict()

    def rollback_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict) or "expected_version" not in payload or "target_version" not in payload:
            raise PolicyValidationError(
                "ERR_MISSING_ROLLBACK_PARAMS",
                "Payload must include expected_version and target_version.",
            )
        receipt = self.cfg_vault.rollback_policy(
            expected_version=payload["expected_version"],
            target_version=payload["target_version"],
        )
        return receipt.to_dict()

    def rank_waitlist(
        self,
        raw_request: dict[str, Any],
        raw_waitlist: Any,
        normalization: str = "whole_batch",
    ) -> dict[str, Any]:
        """Rank a reservation entry whose waitlist pools may be split/shuffled/padded.

        The waitlist layout is canonicalized into one logical batch so mineral quality
        scores and the final list are invariant to how the entry was partitioned. The
        resulting canonical slate is archived through the idempotent audit ledger.
        """
        context = parse_booking_request(raw_request)
        policy = self.cfg_vault.get_active_config()
        outcome = self.waitlist_entry.rank(
            context=context,
            raw_waitlist=raw_waitlist,
            policy=policy,
            normalization=normalization,
        )
        bundle = self.audit_service.record_slate(
            policy=policy,
            fine_result=outcome.fine_result,
            diversity_result=outcome.diversity_result,
            rerank_result=outcome.rerank_result,
            rejected_inputs=outcome.rejected_pools,
            booking_utc_str=outcome.rerank_result.booking_utc,
        )
        return {
            "slate": bundle.to_dict(),
            "waitlist": outcome.to_dict(),
            "fine_scoring": outcome.fine_result.to_dict(),
            "diversity": outcome.diversity_result.to_dict(),
            "freshness_rerank": outcome.rerank_result.to_dict(),
        }

    def rank_waitlist_batches(
        self,
        raw_request: dict[str, Any],
        batch_layouts: Sequence[Any],
        normalization: str = "whole_batch",
    ) -> dict[str, Any]:
        """Convenience alias: pass an explicit list of waitlist shards."""
        return self.rank_waitlist(raw_request=raw_request, raw_waitlist=list(batch_layouts), normalization=normalization)

    def benchmark_weekend_scoring(
        self,
        request_count: int = 10_000,
        *,
        seed: int = 2611,
        requests: Sequence[dict[str, Any]] | None = None,
        pools: Sequence[dict[str, Any]] | None = None,
        output_path: str | Path | None = None,
        memory_limit_mb: int = 32,
    ) -> dict[str, Any]:
        """Run the memory-bounded streaming weekend scoring benchmark."""
        policy = self.cfg_vault.get_active_config()
        parsed_pools: tuple[Any, ...] | None = None
        if pools is not None:
            parsed_pools, _rejected = parse_pool_catalog(list(pools))
        report = run_weekend_scoring_batch(
            request_count=request_count,
            seed=seed,
            policy=policy,
            pools=parsed_pools,
            requests=requests,
            output_path=output_path,
            memory_limit_mb=memory_limit_mb,
        )
        return report.to_dict()

    def triage_temporary_closure(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Classify a weekend batch against a temporary closure and issue safe slates.

        Accepts either ``{"closure": {...}, "requests": [...], "pools": [...]}`` or
        ``{"closures": [...], ...}`` (one triage report per closure).
        """
        raw_requests = payload.get("requests")
        if not isinstance(raw_requests, list) or not raw_requests:
            raise BookingEntryError("ERR_INVALID_TRIAGE_REQUESTS", "Payload must include a non-empty 'requests' list.")
        raw_pools = payload.get("pools")
        if not isinstance(raw_pools, list) or not raw_pools:
            raise BatherInputError("ERR_EMPTY_POOLS", "Triage payload must include a non-empty 'pools' array.", "pools")
        mode = str(payload.get("mode", "classify"))
        record_issued = bool(payload.get("record_issued", True))
        policy = self.cfg_vault.get_active_config()

        closures = payload.get("closures")
        if not isinstance(closures, list) or not closures:
            closure = payload.get("closure")
            if closure is None:
                raise BookingEntryError("ERR_INVALID_CLOSURE", "Payload must include 'closure' or 'closures'.")
            closures = [closure]

        reports = [
            self.triage_service.triage(
                closure=closure,
                raw_requests=raw_requests,
                raw_pools=raw_pools,
                policy=policy,
                mode=mode,
                record_issued=record_issued,
            ).to_dict()
            for closure in closures
        ]
        if len(reports) == 1:
            return reports[0]
        return {"mode": mode, "closure_count": len(reports), "reports": reports}

    # -- Naming aliases for the temporary-closure triage entry -----------------
    def temporary_closure_triage(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.triage_temporary_closure(payload)

    def triage_closure(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.triage_temporary_closure(payload)

    def rank_booking_stream(
        self,
        raw_requests: Sequence[dict[str, Any]],
        raw_pools: Sequence[dict[str, Any]],
    ):
        """Yield compact streaming score rows for a batch of reservations (bounded memory)."""
        from hotspring_pool_rank.booking_entry.streaming_bench import iter_weekend_score_rows

        candidates, _rejected = parse_pool_catalog(list(raw_pools))
        policy = self.cfg_vault.get_active_config()
        yield from iter_weekend_score_rows(iter(raw_requests), candidates, policy)

    def query_audit(self, limit: int = 20, slate_id: str | None = None) -> dict[str, Any]:
        policy = self.cfg_vault.get_active_config()
        return self.audit_service.query_slates(
            active_config_hash=policy.config_hash,
            limit=limit,
            slate_id=slate_id,
        )

    def close(self) -> None:
        self.store.close()


class HotspringRequestHandler(BaseHTTPRequestHandler):
    """Stdlib HTTP JSON request handler for hotspring pool ranking APIs."""

    server_version = "HotspringPoolRank/0.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    @property
    def engine(self) -> HotspringRankingEngine:
        return self.server.engine  # type: ignore[attr-defined]

    def _send_json(self, status: int, body: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
        raw = json.dumps(body, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        for header_name, header_value in (extra_headers or {}).items():
            self.send_header(header_name, header_value)
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length_hdr = self.headers.get("Content-Length", "0")
        try:
            length = int(length_hdr)
        except ValueError as exc:
            raise ValueError("ERR_INVALID_CONTENT_LENGTH: Content-Length must be an integer.") from exc
        if length <= 0 or length > 2_000_000:
            raise ValueError("ERR_INVALID_BODY_SIZE: Request body must be between 1 and 2,000,000 bytes.")
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"ERR_INVALID_JSON: Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("ERR_INVALID_JSON_OBJECT: Request JSON root must be an object.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/healthz":
            self._send_json(HTTPStatus.OK, self.engine.health_snapshot())
            return
        if parsed.path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTE_TABLE})
            return
        if parsed.path == "/api/spring/audit":
            params = parse_qs(parsed.query)
            raw_limit = params.get("limit", ["20"])[0]
            slate_id = params.get("slate_id", [None])[0]
            try:
                limit = int(raw_limit)
                result = self.engine.query_audit(limit=limit, slate_id=slate_id)
                self._send_json(HTTPStatus.OK, result)
            except ValueError as exc:
                code = getattr(exc, "error_code", "ERR_INVALID_AUDIT_QUERY")
                self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": code, "message": str(exc)})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error_code": "ERR_ROUTE_NOT_FOUND", "message": f"Unknown path {parsed.path}"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            body = self._read_json_body()
        except ValueError as exc:
            msg = str(exc)
            code = msg.split(":", 1)[0] if ":" in msg else "ERR_INVALID_JSON"
            self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": code, "message": msg})
            return

        if parsed.path == "/api/spring/rank":
            req_obj = body.get("request") if isinstance(body.get("request"), dict) else body
            pools_obj = body.get("pools")
            try:
                result = self.engine.rank_request(raw_request=req_obj, raw_pools=pools_obj)  # type: ignore[arg-type]
                replay = bool(result.get("slate", {}).get("idempotent_replay"))
                self._send_json(
                    HTTPStatus.OK,
                    result,
                    extra_headers={"X-Idempotent-Replay": "true" if replay else "false"},
                )
            except (BatherInputError, FineScoringError, DiversityMixError, FreshnessRerankError, AuditArchiveError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": exc.error_code, "message": str(exc)})
            return

        if parsed.path in (
            "/api/spring/rank/waitlist",
            "/api/spring/waitlist/rank",
            "/api/spring/waitlist",
            "/api/spring/entry/rank",
            "/api/spring/booking/entry",
            "/api/spring/booking/waitlist",
        ):
            req_obj = body.get("request") if isinstance(body.get("request"), dict) else body
            raw_waitlist = (
                body.get("waitlist")
                or body.get("waitlist_batches")
                or body.get("batches")
                or body.get("shards")
                or body.get("pools")
            )
            normalization = str(body.get("normalization", "whole_batch"))
            try:
                result = self.engine.rank_waitlist(
                    raw_request=req_obj,  # type: ignore[arg-type]
                    raw_waitlist=raw_waitlist,
                    normalization=normalization,
                )
                replay = bool(result.get("slate", {}).get("idempotent_replay"))
                self._send_json(
                    HTTPStatus.OK,
                    result,
                    extra_headers={"X-Idempotent-Replay": "true" if replay else "false"},
                )
            except (BatherInputError, FineScoringError, DiversityMixError, FreshnessRerankError,
                    AuditArchiveError, BookingEntryError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": exc.error_code, "message": str(exc)})
            return

        if parsed.path in (
            "/api/spring/rank/batch",
            "/api/spring/batch/rank",
            "/api/spring/booking/batch",
            "/api/spring/reservation/batch",
        ):
            requests_obj = body.get("requests")
            pools_obj = body.get("pools")
            try:
                if not isinstance(requests_obj, list) or not isinstance(pools_obj, list):
                    raise BookingEntryError(
                        "ERR_INVALID_BATCH_PAYLOAD",
                        "Batch endpoint requires 'requests' and 'pools' arrays.",
                    )
                count = int(body.get("request_count", len(requests_obj)))
                result = self.engine.benchmark_weekend_scoring(
                    request_count=count,
                    requests=requests_obj,
                    pools=pools_obj,
                    seed=int(body.get("seed", 2611)),
                    memory_limit_mb=int(body.get("memory_limit_mb", 32)),
                )
                self._send_json(HTTPStatus.OK, result)
            except (BatherInputError, BookingEntryError, ValueError) as exc:
                code = getattr(exc, "error_code", "ERR_INVALID_BATCH_PAYLOAD")
                self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": code, "message": str(exc)})
            return

        if parsed.path in (
            "/api/spring/closure/triage",
            "/api/spring/triage",
            "/api/spring/closure/temporary",
            "/api/spring/closure/temporary-closure",
            "/api/spring/ops/triage",
        ):
            try:
                result = self.engine.triage_temporary_closure(body)
                self._send_json(HTTPStatus.OK, result)
            except (BatherInputError, BookingEntryError, FineScoringError,
                    DiversityMixError, FreshnessRerankError, AuditArchiveError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": exc.error_code, "message": str(exc)})
            return

        if parsed.path == "/api/spring/policy/publish":
            try:
                receipt = self.engine.publish_policy(body)
                self._send_json(HTTPStatus.OK, receipt)
            except OptimisticLockError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error_code": exc.error_code,
                        "message": str(exc),
                        "current_version": exc.current_version,
                        "expected_version": exc.expected_version,
                    },
                )
            except PolicyValidationError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": exc.error_code, "message": str(exc)})
            return

        if parsed.path == "/api/spring/policy/rollback":
            try:
                receipt = self.engine.rollback_policy(body)
                self._send_json(HTTPStatus.OK, receipt)
            except OptimisticLockError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error_code": exc.error_code,
                        "message": str(exc),
                        "current_version": exc.current_version,
                        "expected_version": exc.expected_version,
                    },
                )
            except (PolicyValidationError, KeyError, StorageWriteError) as exc:
                code = getattr(exc, "error_code", "ERR_ROLLBACK_FAILED")
                self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": code, "message": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error_code": "ERR_ROUTE_NOT_FOUND", "message": f"Unknown path {parsed.path}"})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | Path = ":memory:",
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to an isolated HotspringRankingEngine."""
    engine = HotspringRankingEngine(db_path=db_path)
    httpd = ThreadingHTTPServer((host, port), HotspringRequestHandler)
    httpd.engine = engine  # type: ignore[attr-defined]
    return httpd


def main() -> None:
    host = os.environ.get("HPR_HOST", "0.0.0.0")
    port = int(os.environ.get("HPR_PORT", "8000"))
    db_path = os.environ.get("HPR_DB_PATH", "/app/data/hotspring_rank.sqlite3")
    httpd = create_http_server(host=host, port=port, db_path=db_path)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.engine.close()  # type: ignore[attr-defined]
        httpd.server_close()


if __name__ == "__main__":
    main()
