"""Durable checkpoints and ordered audit events backed by SQLite."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from .models import now, redact


class RunNotFound(KeyError):
    """The requested run does not exist in this store."""


class RunConflict(RuntimeError):
    """Another runner owns the run, or its status disallows the operation."""


def _encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _lease_active(row: sqlite3.Row, at: float) -> bool:
    expires = row["lease_expires"]
    return row["lease_token"] is not None and expires is not None and expires > at


class SQLiteStore:
    """Store run state and event history in a local SQLite database."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = RLock()
        self._connection = sqlite3.connect(
            path, isolation_level=None, check_same_thread=False, timeout=5
        )
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA synchronous = FULL")
            self._connection.executescript(
                """
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    snapshot TEXT NOT NULL,
                    lease_token TEXT,
                    lease_expires REAL
                );
                CREATE TABLE IF NOT EXISTS events (
                    run_id TEXT NOT NULL REFERENCES runs(id),
                    seq INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    data TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    PRIMARY KEY (run_id, seq)
                );
                COMMIT;
                """
            )
        except BaseException:
            self._connection.close()
            raise

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
                self._connection.commit()
            except BaseException:
                if self._connection.in_transaction:
                    self._connection.rollback()
                raise

    def _run(self, run_id: str) -> sqlite3.Row:
        row = self._connection.execute(
            "SELECT snapshot, lease_token, lease_expires FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise RunNotFound(run_id)
        return row

    def create(self, task: str, model: str, *, run_id: str | None = None) -> dict[str, Any]:
        """Create a queued run. Explicit duplicate IDs are rejected."""
        snapshot = {
            "id": uuid4().hex if run_id is None else run_id,
            "task": redact(task),
            "model": redact(model),
            "status": "queued",
            "created_at": now(),
            "report": None,
            "sources": [],
            "evaluations": [],
            "usage": {},
            "gaps": [],
            "stop_reason": None,
        }
        with self._write() as database:
            try:
                database.execute(
                    "INSERT INTO runs (id, snapshot) VALUES (?, ?)",
                    (snapshot["id"], _encode(snapshot)),
                )
            except sqlite3.IntegrityError as exc:
                raise RunConflict(f"Run {snapshot['id']} already exists") from exc
        return snapshot

    def get(self, run_id: str) -> dict[str, Any]:
        """Return the latest committed checkpoint for a run."""
        with self._lock:
            return json.loads(self._run(run_id)["snapshot"])

    def has_active_runner(self, run_id: str) -> bool:
        """Report whether an owner currently holds a valid lease."""
        with self._lock:
            return _lease_active(self._run(run_id), time.time())

    def claim(
        self, run_id: str, *, resume: bool = False, lease_seconds: float
    ) -> tuple[str, dict[str, Any]]:
        """Take exclusive ownership of a queued or resumable run."""
        if not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive and finite")
        with self._write() as database:
            row = self._run(run_id)
            claimed_at = time.time()
            if _lease_active(row, claimed_at):
                raise RunConflict(f"Run {run_id} already has an active runner")
            snapshot = json.loads(row["snapshot"])
            allowed = {"queued", "incomplete", "failed", "running"} if resume else {"queued"}
            if snapshot["status"] not in allowed:
                raise RunConflict(f"Run {run_id} has status {snapshot['status']}")
            token = uuid4().hex
            snapshot["status"] = "running"
            database.execute(
                "UPDATE runs SET snapshot = ?, lease_token = ?, lease_expires = ? WHERE id = ?",
                (_encode(snapshot), token, claimed_at + lease_seconds, run_id),
            )
            return token, snapshot

    def record(
        self,
        run_id: str,
        token: str,
        *,
        kind: str,
        actor: str,
        data: dict[str, Any],
        snapshot: dict[str, Any] | None = None,
        finish: bool = False,
    ) -> dict[str, Any]:
        """Append an event and commit its checkpoint in the same transaction."""
        if snapshot is not None and snapshot.get("id") != run_id:
            raise ValueError("Checkpoint ID does not match the run")
        terminal = {"completed", "incomplete", "failed"}
        if finish and (snapshot is None or snapshot.get("status") not in terminal):
            raise ValueError("Finishing a run requires a terminal checkpoint")
        payload = redact(data)
        encoded_snapshot = _encode(redact(snapshot)) if snapshot is not None else None
        with self._write() as database:
            row = self._run(run_id)
            if row["lease_token"] != token or not _lease_active(row, time.time()):
                raise RunConflict(f"Runner no longer owns {run_id}")
            sequence = database.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
            timestamp = now()
            database.execute(
                """
                INSERT INTO events (run_id, seq, kind, actor, data, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, sequence, kind, actor, _encode(payload), timestamp),
            )
            if finish:
                database.execute(
                    "UPDATE runs SET snapshot = ?, lease_token = NULL, lease_expires = NULL "
                    "WHERE id = ?",
                    (encoded_snapshot, run_id),
                )
            elif encoded_snapshot is not None:
                database.execute(
                    "UPDATE runs SET snapshot = ? WHERE id = ?", (encoded_snapshot, run_id)
                )
            return {
                "seq": sequence,
                "run_id": run_id,
                "kind": kind,
                "actor": actor,
                "data": payload,
                "timestamp": timestamp,
            }

    def events(self, run_id: str, *, after: int = 0) -> list[dict[str, Any]]:
        """Read the run's committed events after a sequence cursor."""
        with self._lock:
            self._run(run_id)
            rows = self._connection.execute(
                """
                SELECT seq, run_id, kind, actor, data, timestamp
                FROM events
                WHERE run_id = ? AND seq > ?
                ORDER BY seq
                """,
                (run_id, after),
            ).fetchall()
        return [dict(row, data=json.loads(row["data"])) for row in rows]

    def close(self) -> None:
        """Release the connection. Committed data remains available on disk."""
        with self._lock:
            self._connection.close()
