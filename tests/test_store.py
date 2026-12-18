"""Cross-connection checks for leases and atomic SQLite writes."""

import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

from research_swarm.store import RunConflict, SQLiteStore


class SQLiteStoreTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "runs.db"
        self.store = SQLiteStore(self.path)
        self.addCleanup(self.store.close)
        self.reader = SQLiteStore(self.path)
        self.addCleanup(self.reader.close)
        self.run_id = self.store.create("Compare library hours", "test/model")["id"]

    def test_restart_reclaims_queued_and_expired_runs(self):
        clock = SimpleNamespace(value=100)
        with patch("research_swarm.store.time", SimpleNamespace(time=lambda: clock.value)):
            first_token, _ = self.reader.claim(self.run_id, resume=True, lease_seconds=5)
            self.assertTrue(self.store.has_active_runner(self.run_id))
            with self.assertRaises(RunConflict):
                self.store.claim(self.run_id, resume=True, lease_seconds=5)

            clock.value = 105
            self.assertFalse(self.store.has_active_runner(self.run_id))
            current_token, state = self.store.claim(self.run_id, resume=True, lease_seconds=5)
            with self.assertRaises(RunConflict):
                self.reader.record(
                    self.run_id, first_token, kind="stale", actor="runner", data={}
                )
            self.store.record(
                self.run_id,
                current_token,
                kind="run.finished",
                actor="orchestrator",
                data={},
                snapshot={**state, "status": "completed"},
                finish=True,
            )
            self.assertFalse(self.reader.has_active_runner(self.run_id))
            self.assertEqual(self.reader.get(self.run_id)["status"], "completed")
            with self.assertRaises(RunConflict):
                self.reader.claim(self.run_id, resume=True, lease_seconds=5)

    def test_claim_and_event_order_across_connections(self):
        start = Barrier(2, timeout=5)

        def claim(store):
            start.wait()
            try:
                token, _ = store.claim(self.run_id, lease_seconds=30)
                return token
            except RunConflict:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            claims = list(pool.map(claim, [self.store, self.reader]))
            tokens = [token for token in claims if token is not None]
            self.assertEqual(len(tokens), 1)

            def append(number):
                store = self.store if number % 2 else self.reader
                store.record(
                    self.run_id,
                    tokens[0],
                    kind="agent.progress",
                    actor="worker",
                    data={"index": number},
                )

            list(pool.map(append, range(32)))

        events = self.reader.events(self.run_id)
        self.assertEqual([item["seq"] for item in events], list(range(1, 33)))
        self.assertEqual(sorted(item["data"]["index"] for item in events), list(range(32)))
        self.assertEqual(self.reader.events(self.run_id, after=31), events[-1:])

    def test_event_checkpoint_and_lease_release_are_atomic(self):
        token, state = self.store.claim(self.run_id, lease_seconds=30)
        terminal = {**state, "status": "completed"}
        with closing(sqlite3.connect(self.path)) as database:
            database.execute(
                """
                CREATE TRIGGER reject_checkpoint BEFORE UPDATE ON runs
                BEGIN SELECT RAISE(ABORT, 'checkpoint failure'); END
                """
            )
            database.commit()
            with self.assertRaisesRegex(sqlite3.IntegrityError, "checkpoint failure"):
                self.store.record(
                    self.run_id, token, kind="run.finished", actor="orchestrator",
                    data={}, snapshot=terminal, finish=True,
                )
            self.assertEqual(self.reader.events(self.run_id), [])
            self.assertEqual(self.reader.get(self.run_id), state)
            self.assertTrue(self.reader.has_active_runner(self.run_id))
            database.execute("DROP TRIGGER reject_checkpoint")
            database.commit()

        event = self.store.record(
            self.run_id, token, kind="run.finished", actor="orchestrator",
            data={"authorization": "Bearer example-credential"},
            snapshot=terminal, finish=True,
        )
        self.assertEqual(event["data"]["authorization"], "[redacted]")
        self.assertEqual(event["seq"], 1)
        self.assertEqual(self.reader.events(self.run_id), [event])
        self.assertEqual(self.reader.get(self.run_id), terminal)
        self.assertFalse(self.reader.has_active_runner(self.run_id))
