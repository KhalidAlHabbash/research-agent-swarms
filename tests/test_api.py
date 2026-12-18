"""HTTP and event-stream tests through FastAPI's normal ASGI entry point."""

import importlib.util
import json
import time
import unittest

from research_swarm import Limits, ModelSpec, SQLiteStore
from test_e2e import SECRET, TASK, ScriptedJudge, ScriptedLLM, make_swarm


HAS_API = all(importlib.util.find_spec(name) for name in ("fastapi", "httpx"))

if HAS_API:
    from fastapi.testclient import TestClient

    from research_swarm.api import create_app


def parse_events(response):
    events = []
    for frame in response.text.strip().split("\n\n"):
        values = dict(line.split(": ", 1) for line in frame.splitlines() if ": " in line)
        if "id" in values and "data" in values:
            events.append((int(values["id"]), json.loads(values["data"])))
    return events


@unittest.skipUnless(HAS_API, "Install the API and HTTP test dependencies to run this suite")
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore(":memory:")
        self.addCleanup(self.store.close)
        self.cloud_llm = ScriptedLLM()
        self.local_llm = ScriptedLLM()
        self.local_judge = ScriptedJudge()
        self.client = self.enterContext(
            TestClient(
                create_app(
                    {
                        "cloud": make_swarm(
                            model=ModelSpec("openrouter/vendor/model", api_key=SECRET),
                            llm=self.cloud_llm,
                            store=self.store,
                        ),
                        "local": make_swarm(
                            llm=self.local_llm,
                            judge=self.local_judge,
                            limits=Limits(max_rounds=1),
                            store=self.store,
                        ),
                    }
                ),
            )
        )

    def submit(self, alias):
        response = self.client.post("/runs", json={"task": TASK, "model": alias})
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["run_id"]

    def wait_for_run(self, run_id):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            response = self.client.get(f"/runs/{run_id}")
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            if data["status"] in {"completed", "incomplete", "failed"}:
                return data
            time.sleep(0.02)
        self.fail(f"Run {run_id} did not reach a terminal status")

    def test_model_selection_reports_and_event_reconnect(self):
        models = self.client.get("/models")
        self.assertEqual(models.status_code, 200, models.text)
        self.assertCountEqual(models.json()["models"], ["cloud", "local"])

        cloud_id = self.submit("cloud")
        local_id = self.submit("local")
        cloud = self.wait_for_run(cloud_id)
        local = self.wait_for_run(local_id)
        self.assertNotEqual(cloud_id, local_id)
        self.assertEqual(cloud["status"], "completed", cloud)
        self.assertEqual(local["status"], "completed", local)
        self.assertEqual(cloud["model"], "cloud")
        self.assertEqual(local["model"], "local")
        self.assertEqual({name for _, name in self.cloud_llm.calls}, {"openrouter/vendor/model"})
        self.assertEqual({name for _, name in self.local_llm.calls}, {"openai/test-local"})

        audit = self.client.get(f"/runs/{cloud_id}/audit")
        self.assertEqual(audit.status_code, 200, audit.text)
        events = audit.json()["events"]
        self.assertGreater(len(events), 2)
        stream = self.client.get(f"/runs/{cloud_id}/events")
        self.assertEqual(stream.status_code, 200, stream.text)
        self.assertIn("text/event-stream", stream.headers["content-type"])
        self.assertEqual(parse_events(stream), [(event["seq"], event) for event in events])

        cursor = events[-2]["seq"]
        resumed = self.client.get(
            f"/runs/{cloud_id}/events",
            headers={"Last-Event-ID": str(cursor)},
        )
        self.assertEqual(parse_events(resumed), [(events[-1]["seq"], events[-1])])
        self.assertNotIn(SECRET, json.dumps([cloud, local, events]))

        rendered = self.client.get(f"/runs/{cloud_id}/report?format=markdown")
        self.assertEqual(rendered.status_code, 200, rendered.text)
        self.assertIn("https://example.com/central-library", rendered.text)

    def test_resume_keeps_the_same_run_id_and_preexisting_audit_events(self):
        self.local_judge.fail_count = 1
        run_id = self.submit("local")
        incomplete = self.wait_for_run(run_id)
        self.assertEqual(incomplete["status"], "incomplete", incomplete)
        original_events = self.client.get(f"/runs/{run_id}/audit").json()["events"]

        resumed = self.client.post(f"/runs/{run_id}/resume")
        self.assertEqual(resumed.status_code, 202, resumed.text)
        self.assertEqual(resumed.json()["run_id"], run_id)

        complete = self.wait_for_run(run_id)
        self.assertEqual(complete["status"], "completed", complete)
        events = self.client.get(f"/runs/{run_id}/audit").json()["events"]
        self.assertEqual(events[:len(original_events)], original_events)
        self.assertGreater(len(events), len(original_events))

    def test_queued_run_can_be_recovered_after_restart(self):
        run_id = make_swarm(store=self.store).new_run(TASK, model_alias="local")
        initial = self.client.get(f"/runs/{run_id}")
        self.assertEqual(initial.status_code, 200, initial.text)
        self.assertEqual(initial.json()["status"], "interrupted")

        resumed = self.client.post(f"/runs/{run_id}/resume")
        self.assertEqual(resumed.status_code, 202, resumed.text)
        completed = self.wait_for_run(run_id)
        self.assertEqual(completed["status"], "completed", completed)

    def test_unknown_model_or_endpoint_override_cannot_start_a_run(self):
        unknown = self.client.post("/runs", json={"task": TASK, "model": "missing"})
        self.assertIn(unknown.status_code, (404, 422), unknown.text)

        override = self.client.post(
            "/runs",
            json={"task": TASK, "model": "cloud", "api_base": "http://127.0.0.1:9000/v1"},
        )
        self.assertEqual(override.status_code, 422, override.text)
        self.assertEqual(self.cloud_llm.calls, [])

    def test_dashboard_and_unknown_run(self):
        dashboard = self.client.get("/")
        self.assertEqual(dashboard.status_code, 200)
        self.assertIn("text/html", dashboard.headers["content-type"])
        self.assertIn("Research Agent Swarms", dashboard.text)
        self.assertEqual(self.client.get("/runs/missing").status_code, 404)


if __name__ == "__main__":
    unittest.main()
