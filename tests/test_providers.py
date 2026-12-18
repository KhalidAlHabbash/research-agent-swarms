"""Provider contract tests using mocked transport and the real evaluation library."""

import asyncio
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from research_swarm import ResearchSwarm
from research_swarm.models import Completion, ModelSpec, SearchHit
from research_swarm.providers import GEvalEvaluator, LiteLLMClient, ProviderError, StaticSearch, TavilySearch


def test_litellm_preserves_model_selection_and_usage(monkeypatch):
    seen = []

    async def acompletion(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=[{"text": " Report "}]))],
            usage=SimpleNamespace(prompt_tokens=25, completion_tokens=8),
            _hidden_params={"response_cost": 0.007},
            model="served-model",
        )

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=acompletion))
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-secret")
    client = LiteLLMClient()

    async def run():
        return [
            await client.complete(ModelSpec(model=model, api_base=base), system="System", prompt="Task")
            for model, base in [
                ("openrouter/provider/model", None),
                ("openai/local-model", "http://127.0.0.1:8000/v1"),
            ]
        ]

    cloud, local = asyncio.run(run())
    assert cloud == local == Completion(
        text="Report", input_tokens=25, output_tokens=8, cost_usd=0.007, actual_model="served-model",
    )
    assert seen[0]["model"] == "openrouter/provider/model"
    assert "api_key" not in seen[0]
    assert seen[1]["api_base"] == "http://127.0.0.1:8000/v1"
    assert seen[1]["api_key"] == "local"


def test_provider_error_does_not_echo_credentials(monkeypatch):
    class TransportError(Exception):
        status_code = 401

    async def acompletion(**kwargs):
        raise TransportError("header contains a private credential")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=acompletion))
    with pytest.raises(ProviderError, match=r"^LiteLLM request failed \(HTTP 401\)\.$"):
        asyncio.run(
            LiteLLMClient().complete(ModelSpec(model="openrouter/test"), system="System", prompt="Task")
        )


def test_tavily_search_extract_and_fallback(monkeypatch):
    httpx = pytest.importorskip("httpx")
    tavily = pytest.importorskip("tavily")
    actual_client = tavily.AsyncTavilyClient
    requested = []

    def handle(request):
        body = json.loads(request.content)
        requested.append((request.url.path, body))
        if request.url.path == "/search":
            return httpx.Response(
                200,
                json={"results": [
                    {"url": "https://example.org/report", "title": "Report", "content": "First snippet"},
                    {"url": "http://127.0.0.1/private", "title": "Private", "content": "Ignore"},
                    {"url": "https://example.com/other", "title": "Other", "content": "Fallback"},
                ]},
            )
        return httpx.Response(
            200,
            json={"results": [{
                "url": "https://example.org/report", "raw_content": "Extracted evidence",
            }], "failed_results": [{"url": "https://example.com/other"}]},
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            monkeypatch.setattr(
                tavily, "AsyncTavilyClient", lambda **args: actual_client(client=http, **args),
            )
            return await TavilySearch("test-key").search("energy audit", max_results=2)

    hits = asyncio.run(run())
    assert [path for path, _ in requested] == ["/search", "/extract"]
    assert requested[1][1]["urls"] == ["https://example.org/report", "https://example.com/other"]
    assert hits == [
        SearchHit(url="https://example.org/report", title="Report", excerpt="Extracted evidence"),
        SearchHit(url="https://example.com/other", title="Other", excerpt="Fallback"),
    ]


def test_static_search_ranks_and_limits():
    broad = SearchHit(url="https://example.org/a", title="Energy", excerpt="Annual usage")
    exact = SearchHit(url="https://example.org/b", title="Solar energy", excerpt="Solar energy audit")
    search = StaticSearch([broad, exact])
    assert asyncio.run(search.search("solar energy audit", max_results=1)) == [exact]
    assert asyncio.run(search.search("music", max_results=2)) == []


def test_real_deepeval_uses_configured_judge_and_evidence(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
    pytest.importorskip("deepeval")
    calls = []

    class LocalJudge:
        async def complete(self, model, *, system, prompt):
            calls.append((model, system, prompt))
            return Completion(text='{"score": 9, "reason": "Evidence supports the report."}')

    model = ModelSpec(model="openai/local-judge", api_base="http://127.0.0.1:8000/v1")
    evaluator = GEvalEvaluator(client=LocalJudge(), thresholds={"groundedness": 1.0})
    results = asyncio.run(evaluator.evaluate(
        "Summarize output",
        {"summary": "Output was 42 [S1]."},
        [{"id": "S1", "excerpt": "Measured output was 42."}],
        model,
    ))

    assert [result.metric for result in results] == ["coverage", "groundedness", "relevance_coherence"]
    assert len(calls) == 3
    assert all(selected == model for selected, _, _ in calls)
    assert "Measured output was 42." in calls[1][2]
    assert [result.score for result in results] == [0.9, 0.9, 0.9]
    assert results[1].threshold == 1.0


def test_swarm_completes_with_actual_litellm_and_geval_over_loopback(monkeypatch):
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    pytest.importorskip("litellm")
    pytest.importorskip("deepeval")
    excerpt = "The solar plant generated 42 MWh."
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = request["model"]
            system = request["messages"][0]["content"]
            requests.append((self.path, model, self.headers["Authorization"]))
            if model == "local-judge":
                reply = {"score": 10, "reason": "The source supports the findings."}
            elif system.startswith("Stage: plan"):
                reply = {"objectives": [{"question": "Solar output", "query": "solar plant"}]}
            elif system.startswith("Stage: synthesize"):
                reply = {
                    "summary": excerpt,
                    "findings": [{"objective_id": "T1", "text": excerpt, "source_ids": ["S1"]}],
                    "limitations": [],
                    "conclusion": excerpt,
                }
            else:
                self.send_error(400, "Unexpected stage")
                return
            response = json.dumps({
                "id": "chatcmpl-test", "created": 1, "model": model, "object": "chat.completion",
                "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(reply)},
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            swarm = ResearchSwarm(
                ModelSpec(model="openai/local-main", api_base=base),
                role_models={"judge": ModelSpec(model="openai/local-judge", api_base=base)},
                search_provider=StaticSearch([
                    SearchHit(url="https://example.org/solar", title="Solar plant", excerpt=excerpt),
                ]),
            )
            result = swarm.run("Summarize solar output.")
        finally:
            server.shutdown()
            thread.join()

    assert result.status == "completed", result.to_dict()
    assert result.report["findings"][0]["source_ids"] == ["S1"]
    assert result.usage["input_tokens"] == 8
    assert len(result.evaluations) == 3
    assert [item[1] for item in requests] == ["local-main"] * 2 + ["local-judge"] * 3
    assert all(path == "/v1/chat/completions" and key == "Bearer local" for path, _, key in requests)
    assert any(event["kind"] == "evaluation.finished" for event in swarm.audit(result.id))
