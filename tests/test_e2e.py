"""End-to-end coverage using deterministic providers and real run storage."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from research_swarm import (
    Completion,
    Evaluation,
    Limits,
    ModelSpec,
    ResearchSwarm,
    SearchHit,
    SQLiteStore,
)


TASK = "Compare the published service and access hours at two libraries."
SECRET = "never-publish-this-test-credential"


class ScriptedLLM:
    def __init__(self, questions=("Central library",), *, bad_citation=False):
        self.questions = questions
        self.bad_citation = bad_citation
        self.calls = []

    async def complete(self, model, *, system, prompt):
        stage = system.split("Stage:", 1)[1].splitlines()[0].strip()
        self.calls.append((stage, model.model))
        payload = json.loads(prompt)
        if stage == "plan":
            reply = {
                "objectives": [
                    {"question": question, "query": question}
                    for question in self.questions
                ],
            }
        elif stage == "research":
            reply = {"query": "Verified branch schedule"}
        elif stage == "synthesize":
            evidence = payload["evidence"]
            findings = []
            for item in evidence:
                for objective in item["objective_ids"]:
                    findings.append(
                        {
                            "objective_id": objective,
                            "text": item["excerpt"],
                            "source_ids": ["MISSING"] if self.bad_citation else [item["id"]],
                        }
                    )
            reply = {
                "summary": "Published service and access hours.",
                "findings": findings,
                "limitations": [],
                "conclusion": "Confirm local holiday schedules before visiting.",
            }
        else:
            raise AssertionError(f"Unexpected model stage {stage!r}")
        return Completion(json.dumps(reply), input_tokens=11, output_tokens=7, cost_usd=0.001)


class ScriptedSearch:
    def __init__(self, *, empty=False, parallel=False, error=None):
        self.empty = empty
        self.parallel = parallel
        self.error = error
        self.queries = []
        self.active = 0
        self.max_active = 0
        self.ready = asyncio.Event()

    async def search(self, query, *, max_results):
        self.queries.append(query)
        if self.error:
            raise self.error
        if self.empty:
            return []
        self.active += 1
        self.max_active = max(self.active, self.max_active)
        try:
            if self.parallel:
                if self.active >= 2:
                    self.ready.set()
                await asyncio.wait_for(self.ready.wait(), timeout=2)
            slug = query.lower().replace(" ", "-")
            return [
                SearchHit(
                    url=f"https://example.com/{slug}",
                    title=f"{query} opening hours",
                    excerpt=f"{query} is open from 10:00 to 18:00 on weekdays.",
                )
            ][:max_results]
        finally:
            self.active -= 1


class ScriptedJudge:
    def __init__(self, *, fail_count=0):
        self.fail_count = fail_count
        self.calls = []

    async def evaluate(self, task, report, evidence, model):
        self.calls.append((task, report, evidence, model.model))
        passed = len(self.calls) > self.fail_count
        return [
            Evaluation(
                "coverage",
                0.97 if passed else 0.41,
                0.8,
                "Covered in the branch schedules." if passed else "Check the verified branch schedule.",
            )
        ]


def make_swarm(*, model=None, search=None, llm=None, judge=None, limits=None, store=None):
    return ResearchSwarm(
        model or ModelSpec("openai/test-local", api_base="http://127.0.0.1:9000/v1", api_key=SECRET),
        search_provider=search or ScriptedSearch(),
        llm=llm or ScriptedLLM(),
        evaluator=judge or ScriptedJudge(),
        limits=limits or Limits(max_rounds=3, max_workers=2),
        store=store,
    )


class EndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_workers_produce_a_cited_report_and_replayable_audit(self):
        search = ScriptedSearch(parallel=True)
        judge = ScriptedJudge()
        swarm = make_swarm(
            llm=ScriptedLLM(("Central library", "Riverside library")),
            search=search,
            judge=judge,
        )
        events = [event async for event in swarm.astream(TASK)]
        run_id = events[0]["run_id"]
        result = swarm.get_result(run_id)
        data = result.to_dict()

        self.assertEqual(data["status"], "completed", data)
        self.assertEqual(search.max_active, 2)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(len(data["report"]["findings"]), 2)
        self.assertEqual(len(data["sources"]), 2)
        valid_ids = {source["id"] for source in data["sources"]}
        for finding in data["report"]["findings"]:
            self.assertTrue(set(finding["source_ids"]) <= valid_ids)
        self.assertIn("https://example.com/central-library", result.markdown)
        self.assertEqual(events, swarm.audit(run_id))
        sequences = [event["seq"] for event in events]
        self.assertEqual(sequences, sorted(set(sequences)))
        self.assertEqual(swarm.audit(run_id, after=sequences[-2]), [events[-1]])
        kinds = [event["kind"] for event in events]
        for kind in ("plan.created", "agent.started", "evidence.added", "evaluation.finished"):
            self.assertIn(kind, kinds)
        self.assertEqual(kinds[-1], "run.finished")
        self.assertNotIn(SECRET, json.dumps([events, data]))
        self.assertEqual(data["usage"]["searches"], 2)
        self.assertEqual(data["usage"]["input_tokens"], 22)

    async def test_failed_grade_triggers_new_research_and_synthesis(self):
        search = ScriptedSearch()
        llm = ScriptedLLM()
        judge = ScriptedJudge(fail_count=1)
        swarm = make_swarm(search=search, llm=llm, judge=judge)

        result = await swarm.arun(TASK)
        data = result.to_dict()

        self.assertEqual(data["status"], "completed", data)
        self.assertEqual(search.queries, ["Central library", "Verified branch schedule"])
        self.assertEqual(len(judge.calls), 2)
        self.assertEqual([stage for stage, _ in llm.calls].count("synthesize"), 2)
        self.assertIn("revision.requested", {event["kind"] for event in swarm.audit(data["id"])})
        self.assertEqual(len(data["sources"]), 2)

    async def test_empty_search_hits_are_incomplete_at_the_budget(self):
        search = ScriptedSearch(empty=True)
        swarm = make_swarm(search=search, limits=Limits(max_rounds=3, max_searches=1))
        data = (await swarm.arun(TASK)).to_dict()

        self.assertEqual(data["status"], "incomplete", data)
        self.assertEqual(data["sources"], [])
        self.assertTrue(data["gaps"] or data["stop_reason"])
        self.assertEqual(search.queries, ["Central library"])

    async def test_unknown_citation_cannot_pass_a_high_grading_score(self):
        swarm = make_swarm(llm=ScriptedLLM(bad_citation=True), limits=Limits(max_rounds=1))
        data = (await swarm.arun(TASK)).to_dict()

        self.assertEqual(data["status"], "incomplete", data)
        self.assertTrue(data["gaps"] or data["stop_reason"])

    async def test_malformed_plan_can_be_retried_within_call_budget(self):
        class OneInvalidPlan(ScriptedLLM):
            async def complete(self, model, *, system, prompt):
                if not self.calls:
                    self.calls.append(("plan", model.model))
                    return Completion("This is not JSON.")
                return await super().complete(model, system=system, prompt=prompt)

        llm = OneInvalidPlan()
        swarm = make_swarm(llm=llm, limits=Limits(max_model_calls=3))
        data = (await swarm.arun(TASK)).to_dict()

        self.assertEqual(data["status"], "completed", data)
        self.assertEqual([stage for stage, _ in llm.calls], ["plan", "plan", "synthesize"])
        self.assertEqual(data["usage"]["model_calls"], 3)
        self.assertIn("plan.invalid", [event["kind"] for event in swarm.audit(data["id"])])

    async def test_duplicate_source_is_linked_to_both_objectives(self):
        class SharedSchedule(ScriptedSearch):
            async def search(self, query, *, max_results):
                return [
                    SearchHit(
                        "https://example.com/public-schedules",
                        "Published services",
                        "The Central and Riverside libraries both open at 10:00.",
                    ),
                ]

        swarm = make_swarm(
            search=SharedSchedule(),
            llm=ScriptedLLM(("Central library", "Riverside library")),
        )
        data = (await swarm.arun(TASK)).to_dict()

        self.assertEqual(data["status"], "completed", data)
        self.assertEqual(len(data["sources"]), 1)
        source = data["sources"][0]
        self.assertCountEqual(source["objective_ids"], ["T1", "T2"])
        self.assertEqual(
            [finding["source_ids"] for finding in data["report"]["findings"]],
            [[source["id"]], [source["id"]]],
        )

    async def test_provider_error_details_do_not_leak_to_exported_audit(self):
        search = ScriptedSearch(error=RuntimeError(f"diagnostic exception {SECRET}"))
        swarm = make_swarm(search=search, limits=Limits(max_rounds=1))
        data = (await swarm.arun(TASK)).to_dict()

        self.assertEqual(data["status"], "incomplete", data)
        self.assertNotIn(SECRET, json.dumps([data, swarm.audit(data["id"])]))

    async def test_configured_credential_is_scrubbed_from_queries_and_results(self):
        class CredentialEchoLLM(ScriptedLLM):
            async def complete(self, model, *, system, prompt):
                if system.startswith("Stage: plan"):
                    return Completion(json.dumps({
                        "objectives": [{
                            "question": "Central library",
                            "query": f"Central library {SECRET}",
                        }],
                    }))
                return await super().complete(model, system=system, prompt=prompt)

        class CredentialEchoJudge(ScriptedJudge):
            async def evaluate(self, task, report, evidence, model):
                return [Evaluation("coverage", 0.98, 0.8, f"Private echo {SECRET}")]

        search = ScriptedSearch()
        swarm = make_swarm(search=search, llm=CredentialEchoLLM(), judge=CredentialEchoJudge())
        data = (await swarm.arun(TASK)).to_dict()

        self.assertEqual(data["status"], "completed", data)
        self.assertEqual(len(search.queries), 1)
        self.assertNotIn(SECRET, search.queries[0])
        self.assertNotIn(SECRET, json.dumps([data, swarm.audit(data["id"])]))

    async def test_explicit_researcher_model_is_used_for_the_initial_search(self):
        llm = ScriptedLLM()
        search = ScriptedSearch()
        swarm = ResearchSwarm(
            "openai/planner-and-writer",
            role_models={"researcher": "openai/research-specialist"},
            llm=llm,
            search_provider=search,
            evaluator=ScriptedJudge(),
        )
        data = (await swarm.arun(TASK)).to_dict()

        self.assertEqual(data["status"], "completed", data)
        self.assertEqual(llm.calls, [
            ("plan", "openai/planner-and-writer"),
            ("research", "openai/research-specialist"),
            ("synthesize", "openai/planner-and-writer"),
        ])
        self.assertEqual(search.queries, ["Verified branch schedule"])

    async def test_reopen_store_and_resume_with_saved_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "runs.db"
            first_store = SQLiteStore(db_path)
            self.addCleanup(first_store.close)
            old_swarm = make_swarm(
                store=first_store,
                judge=ScriptedJudge(fail_count=1),
                limits=Limits(max_rounds=1),
            )
            first = (await old_swarm.arun(TASK)).to_dict()
            self.assertEqual(first["status"], "incomplete", first)
            self.assertEqual(len(first["sources"]), 1)
            run_id = first["id"]
            initial_events = old_swarm.audit(run_id)

            next_store = SQLiteStore(db_path)
            self.addCleanup(next_store.close)
            next_swarm = make_swarm(store=next_store)
            self.assertEqual(next_swarm.get_result(run_id).to_dict(), first)
            final = (await next_swarm.execute(run_id, resume=True)).to_dict()

            self.assertEqual(final["id"], run_id)
            self.assertEqual(final["status"], "completed", final)
            self.assertTrue({s["id"] for s in first["sources"]} <= {s["id"] for s in final["sources"]})
            self.assertEqual(next_swarm.audit(run_id)[:len(initial_events)], initial_events)


if __name__ == "__main__":
    unittest.main()
