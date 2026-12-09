"""SQLite WAL storage, optimistic version locking, atomic export, and config-hash cache."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted with trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_config_hash(payload: dict[str, Any]) -> str:
    """Compute a stable SHA-256 digest over a JSON-serializable configuration dict."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class OptimisticLockError(ValueError):
    """Raised when a policy mutation carries a stale expected version."""

    def __init__(self, error_code: str, message: str, current_version: int, expected_version: int) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.current_version = current_version
        self.expected_version = expected_version


class StorageWriteError(OSError):
    """Raised when atomic filesystem export fails."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class PolicyHeadRecord:
    version: int
    policy_tag: str
    config_hash: str
    payload: dict[str, Any]
    created_utc: str
    storage_mode: str


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """Atomically write JSON to target_path using NamedTemporaryFile and os.replace."""
    dest = Path(target_path)
    tmp_path: Path | None = None
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(dest.parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        return dest
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise StorageWriteError("ERR_ATOMIC_EXPORT_FAILED", f"Atomic JSON export failed: {exc}") from exc


class SpringWalStore:
    """Thread-safe SQLite WAL store with optimistic policy locking and config-hash cache."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        self.requested_path = str(db_path)
        self.storage_mode = "SQLITE_WAL"
        self.fallback_reason = ""
        self._invalidation_hooks: list[Callable[[str, int], None]] = []
        self._conn = self._open_connection(db_path)
        self._init_schema()

    def _open_connection(self, db_path: str | Path) -> sqlite3.Connection:
        if str(db_path) == ":memory:":
            self.storage_mode = "MEMORY"
            return sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)

        target = Path(db_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False, isolation_level=None)
            mode_row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            # Verify write capability immediately so read-only mounts fall back deterministically.
            conn.execute("CREATE TABLE IF NOT EXISTS _wal_probe (k INTEGER PRIMARY KEY);")
            conn.execute("DELETE FROM _wal_probe;")
            self.storage_mode = "SQLITE_WAL" if mode_row and str(mode_row[0]).lower() == "wal" else "SQLITE_DISK"
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.storage_mode = "FALLBACK_MEMORY"
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.execute("PRAGMA foreign_keys=ON;")
            return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS spring_policy_revisions (
                    version INTEGER PRIMARY KEY,
                    policy_tag TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS spring_policy_head (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    active_version INTEGER NOT NULL,
                    active_config_hash TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS spring_stage_cache (
                    cache_key TEXT PRIMARY KEY,
                    stage_name TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS spring_audit_slates (
                    slate_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    status_code TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                """
            )

    def register_invalidation_hook(self, callback: Callable[[str, int], None]) -> None:
        """Register a listener invoked with (new_config_hash, new_version) on policy changes."""
        with self._lock:
            self._invalidation_hooks.append(callback)

    def _notify_invalidation(self, config_hash: str, version: int) -> None:
        for hook in list(self._invalidation_hooks):
            hook(config_hash, version)

    def seed_initial_policy(self, policy_payload: dict[str, Any], policy_tag: str = "baseline-v1") -> PolicyHeadRecord:
        """Seed version 1 only if no policy revisions exist yet."""
        with self._lock:
            existing = self.get_active_policy()
            if existing is not None:
                return existing
            cfg_hash = canonical_config_hash(policy_payload)
            now = utc_now_iso()
            serialized = json.dumps(policy_payload, sort_keys=True, ensure_ascii=False)
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute("SELECT active_version FROM spring_policy_head WHERE id = 1;").fetchone()
                if row is not None:
                    self._conn.execute("ROLLBACK;")
                    loaded = self.get_active_policy()
                    assert loaded is not None
                    return loaded
                self._conn.execute(
                    """
                    INSERT INTO spring_policy_revisions
                        (version, policy_tag, config_hash, payload_json, created_utc, is_active)
                    VALUES (?, ?, ?, ?, ?, 1);
                    """,
                    (1, policy_tag, cfg_hash, serialized, now),
                )
                self._conn.execute(
                    """
                    INSERT INTO spring_policy_head (id, active_version, active_config_hash, updated_utc)
                    VALUES (1, 1, ?, ?);
                    """,
                    (cfg_hash, now),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            self._notify_invalidation(cfg_hash, 1)
            return PolicyHeadRecord(
                version=1,
                policy_tag=policy_tag,
                config_hash=cfg_hash,
                payload=dict(policy_payload),
                created_utc=now,
                storage_mode=self.storage_mode,
            )

    def get_active_policy(self) -> PolicyHeadRecord | None:
        """Return currently active policy head record, or None if uninitialized."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT r.version, r.policy_tag, r.config_hash, r.payload_json, r.created_utc
                FROM spring_policy_head h
                JOIN spring_policy_revisions r ON r.version = h.active_version
                WHERE h.id = 1;
                """
            ).fetchone()
            if row is None:
                return None
            return PolicyHeadRecord(
                version=int(row[0]),
                policy_tag=str(row[1]),
                config_hash=str(row[2]),
                payload=json.loads(row[3]),
                created_utc=str(row[4]),
                storage_mode=self.storage_mode,
            )

    def get_policy_version(self, version: int) -> PolicyHeadRecord | None:
        """Fetch a specific policy revision by version number."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT version, policy_tag, config_hash, payload_json, created_utc
                FROM spring_policy_revisions
                WHERE version = ?;
                """,
                (int(version),),
            ).fetchone()
            if row is None:
                return None
            return PolicyHeadRecord(
                version=int(row[0]),
                policy_tag=str(row[1]),
                config_hash=str(row[2]),
                payload=json.loads(row[3]),
                created_utc=str(row[4]),
                storage_mode=self.storage_mode,
            )

    def list_policy_revisions(self) -> list[dict[str, Any]]:
        """List all policy revisions ordered newest first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT version, policy_tag, config_hash, created_utc, is_active
                FROM spring_policy_revisions
                ORDER BY version DESC;
                """
            ).fetchall()
            return [
                {
                    "version": int(r[0]),
                    "policy_tag": str(r[1]),
                    "config_hash": str(r[2]),
                    "created_utc": str(r[3]),
                    "is_active": bool(r[4]),
                }
                for r in rows
            ]

    def publish_policy_revision(
        self,
        expected_version: int,
        policy_payload: dict[str, Any],
        policy_tag: str,
    ) -> PolicyHeadRecord:
        """Publish a new policy revision with BEGIN IMMEDIATE optimistic version checking."""
        cfg_hash = canonical_config_hash(policy_payload)
        now = utc_now_iso()
        serialized = json.dumps(policy_payload, sort_keys=True, ensure_ascii=False)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                head = self._conn.execute("SELECT active_version FROM spring_policy_head WHERE id = 1;").fetchone()
                current_version = int(head[0]) if head is not None else 0
                if expected_version != current_version:
                    self._conn.execute("ROLLBACK;")
                    raise OptimisticLockError(
                        "ERR_STALE_POLICY_VERSION",
                        f"Expected active version {expected_version}, but current version is {current_version}.",
                        current_version=current_version,
                        expected_version=expected_version,
                    )
                max_row = self._conn.execute("SELECT COALESCE(MAX(version), 0) FROM spring_policy_revisions;").fetchone()
                next_version = int(max_row[0]) + 1
                self._conn.execute("UPDATE spring_policy_revisions SET is_active = 0 WHERE is_active = 1;")
                self._conn.execute(
                    """
                    INSERT INTO spring_policy_revisions
                        (version, policy_tag, config_hash, payload_json, created_utc, is_active)
                    VALUES (?, ?, ?, ?, ?, 1);
                    """,
                    (next_version, policy_tag, cfg_hash, serialized, now),
                )
                if head is None:
                    self._conn.execute(
                        "INSERT INTO spring_policy_head (id, active_version, active_config_hash, updated_utc) VALUES (1, ?, ?, ?);",
                        (next_version, cfg_hash, now),
                    )
                else:
                    self._conn.execute(
                        "UPDATE spring_policy_head SET active_version = ?, active_config_hash = ?, updated_utc = ? WHERE id = 1;",
                        (next_version, cfg_hash, now),
                    )
                self._conn.execute("DELETE FROM spring_stage_cache WHERE config_hash != ?;", (cfg_hash,))
                self._conn.execute("COMMIT;")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise
            self._notify_invalidation(cfg_hash, next_version)
            return PolicyHeadRecord(
                version=next_version,
                policy_tag=policy_tag,
                config_hash=cfg_hash,
                payload=dict(policy_payload),
                created_utc=now,
                storage_mode=self.storage_mode,
            )

    def rollback_policy_revision(self, expected_version: int, target_version: int) -> PolicyHeadRecord:
        """Roll back active policy to target_version while creating a monotonic audit version or pointer."""
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                head = self._conn.execute("SELECT active_version FROM spring_policy_head WHERE id = 1;").fetchone()
                current_version = int(head[0]) if head is not None else 0
                if expected_version != current_version:
                    self._conn.execute("ROLLBACK;")
                    raise OptimisticLockError(
                        "ERR_STALE_POLICY_VERSION",
                        f"Expected active version {expected_version}, but current version is {current_version}.",
                        current_version=current_version,
                        expected_version=expected_version,
                    )
                target_row = self._conn.execute(
                    "SELECT version, policy_tag, config_hash, payload_json FROM spring_policy_revisions WHERE version = ?;",
                    (int(target_version),),
                ).fetchone()
                if target_row is None:
                    self._conn.execute("ROLLBACK;")
                    raise KeyError(f"ERR_TARGET_VERSION_NOT_FOUND: version {target_version} does not exist")
                cfg_hash = str(target_row[2])
                policy_tag = str(target_row[1])
                payload_json = str(target_row[3])
                self._conn.execute("UPDATE spring_policy_revisions SET is_active = 0 WHERE is_active = 1;")
                self._conn.execute("UPDATE spring_policy_revisions SET is_active = 1 WHERE version = ?;", (int(target_version),))
                self._conn.execute(
                    "UPDATE spring_policy_head SET active_version = ?, active_config_hash = ?, updated_utc = ? WHERE id = 1;",
                    (int(target_version), cfg_hash, now),
                )
                self._conn.execute("DELETE FROM spring_stage_cache WHERE config_hash != ?;", (cfg_hash,))
                self._conn.execute("COMMIT;")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise
            self._notify_invalidation(cfg_hash, int(target_version))
            return PolicyHeadRecord(
                version=int(target_version),
                policy_tag=policy_tag,
                config_hash=cfg_hash,
                payload=json.loads(payload_json),
                created_utc=now,
                storage_mode=self.storage_mode,
            )

    def put_stage_cache(self, stage_name: str, key_suffix: str, config_hash: str, payload: dict[str, Any]) -> None:
        """Persist stage cache entry bound to config_hash."""
        cache_key = f"{stage_name}:{config_hash}:{key_suffix}"
        now = utc_now_iso()
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    INSERT INTO spring_stage_cache (cache_key, stage_name, config_hash, result_json, updated_utc)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        config_hash = excluded.config_hash,
                        result_json = excluded.result_json,
                        updated_utc = excluded.updated_utc;
                    """,
                    (cache_key, stage_name, config_hash, serialized, now),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def get_stage_cache(self, stage_name: str, key_suffix: str, expected_config_hash: str) -> dict[str, Any] | None:
        """Retrieve stage cache only if its bound config_hash matches expected_config_hash."""
        cache_key = f"{stage_name}:{expected_config_hash}:{key_suffix}"
        with self._lock:
            row = self._conn.execute(
                "SELECT config_hash, result_json FROM spring_stage_cache WHERE cache_key = ?;",
                (cache_key,),
            ).fetchone()
            if row is None or str(row[0]) != expected_config_hash:
                return None
            return json.loads(row[1])

    def count_stage_cache(self, stage_name: str | None = None) -> int:
        with self._lock:
            if stage_name is None:
                row = self._conn.execute("SELECT COUNT(*) FROM spring_stage_cache;").fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) FROM spring_stage_cache WHERE stage_name = ?;", (stage_name,)).fetchone()
            return int(row[0]) if row else 0

    def get_audit_slate(self, slate_id: str) -> dict[str, Any] | None:
        """Fetch one archived slate record by deterministic slate id (original payload)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT slate_id, request_id, config_hash, policy_version, status_code, payload_json, created_utc
                FROM spring_audit_slates WHERE slate_id = ?;
                """,
                (slate_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "slate_id": str(row[0]),
                "request_id": str(row[1]),
                "config_hash": str(row[2]),
                "policy_version": int(row[3]),
                "status_code": str(row[4]),
                "payload": json.loads(row[5]),
                "created_utc": str(row[6]),
            }

    def save_audit_slate(
        self,
        slate_id: str,
        request_id: str,
        config_hash: str,
        policy_version: int,
        status_code: str,
        payload: dict[str, Any],
    ) -> bool:
        """Archive a slate exactly once per slate_id.

        Timeout retries re-execute the same deterministic ranking and arrive with the
        same slate_id. The first issued record is the authoritative original: a
        conflicting insert is ignored (``ON CONFLICT DO NOTHING``) so a retry can never
        overwrite the archived original or its ``created_utc``. Returns True when a new
        row was inserted and False when the original row was already present.
        """
        now = utc_now_iso()
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT 1 FROM spring_audit_slates WHERE slate_id = ?;",
                    (slate_id,),
                ).fetchone()
                if existing is not None:
                    # Keep the original row untouched; commit the (read-only) immediate txn.
                    self._conn.execute("COMMIT;")
                    return False
                self._conn.execute(
                    """
                    INSERT INTO spring_audit_slates
                        (slate_id, request_id, config_hash, policy_version, status_code, payload_json, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (slate_id, request_id, config_hash, int(policy_version), status_code, serialized, now),
                )
                self._conn.execute("COMMIT;")
                return True
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def list_audit_slates(self, limit: int = 20, slate_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if slate_id:
                rows = self._conn.execute(
                    """
                    SELECT slate_id, request_id, config_hash, policy_version, status_code, payload_json, created_utc
                    FROM spring_audit_slates WHERE slate_id = ?;
                    """,
                    (slate_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT slate_id, request_id, config_hash, policy_version, status_code, payload_json, created_utc
                    FROM spring_audit_slates ORDER BY created_utc DESC, rowid DESC LIMIT ?;
                    """,
                    (max(1, int(limit)),),
                ).fetchall()
            return [
                {
                    "slate_id": str(r[0]),
                    "request_id": str(r[1]),
                    "config_hash": str(r[2]),
                    "policy_version": int(r[3]),
                    "status_code": str(r[4]),
                    "payload": json.loads(r[5]),
                    "created_utc": str(r[6]),
                }
                for r in rows
            ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
