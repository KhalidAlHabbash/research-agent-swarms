# Research Agent Swarms

A Python library for running evidence-backed research with a model you choose. The orchestrator breaks a task into objectives, delegates parallel web searches, and evaluates a cited report. When a draft falls short, it sends feedback into another round of research and synthesis.

```text
Task → Orchestrator → Parallel research workers → Cited draft → G-Eval
                           ↑                                      │
                           └───────── Follow-up research ─────────┘
```

## Install

Python 3.11 or later. From a checkout of this project:

```sh
python -m pip install .
# Include the HTTP API and dashboard:
python -m pip install '.[api]'
```

For cloud research, set `OPENROUTER_API_KEY` and `TAVILY_API_KEY` in your environment. LiteLLM also accepts direct provider model IDs and their corresponding credentials.

## Run a task

```python
import os

from research_swarm import ResearchSwarm, SQLiteStore

store = SQLiteStore("research.sqlite3")
swarm = ResearchSwarm(
    model=f"openrouter/{os.environ['RESEARCH_MODEL_ID']}",
    store=store,
)
result = swarm.run("Compare battery recycling policies in France and Germany.")
print(result.markdown)
print(result.status, result.id)
print(result.evaluations)
print(swarm.audit(result.id))
```

Set `RESEARCH_MODEL_ID` to an OpenRouter catalog ID such as `openai/gpt-4o`. Change that ID between runs to switch models. Use `await swarm.arun(task)` inside an async application. To drive your own UI, iterate `swarm.stream(task)` or `swarm.astream(task)`, then load the result using the run ID in each event. Use `result.to_dict()` for structured JSON.

`role_models` can override the `orchestrator`, `researcher`, `synthesizer` and `judge` models. An independent judge is useful when the research model’s own reports are being assessed. Supply a `ModelSpec` for roles that need a custom endpoint or credentials.

## Start the API and dashboard

```sh
research-swarm --db research.sqlite3 serve \
  --model "cloud=openrouter/$RESEARCH_MODEL_ID" \
  --model "alternate=openrouter/$RESEARCH_ALTERNATE_MODEL_ID"
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) to select a configured model, submit a task, watch agents and searches, and view the report and audit trail. Save the run ID to reopen a result after a restart. Configure the server with stable model aliases for resumed jobs.

| Endpoint | Purpose |
| --- | --- |
| `GET /models` | List available model aliases |
| `POST /runs` | Submit JSON with `task` and `model` |
| `GET /runs/{run_id}` | Read status and the structured result |
| `GET /runs/{run_id}/events` | Stream server-sent events and replay with `Last-Event-ID` or `?after=N` |
| `GET /runs/{run_id}/audit` | Read ordered audit events |
| `GET /runs/{run_id}/report?format=markdown` | Read the report in Markdown |
| `POST /runs/{run_id}/resume` | Continue an incomplete or interrupted run |

The dashboard and API are for a trusted operator. The CLI binds to loopback by default. Use an authenticated gateway and access controls for shared deployments. The SQLite file contains tasks, excerpts and reports, so store it somewhere appropriate for that data.

## Run on-premises

Point LiteLLM at an OpenAI-compatible inference endpoint inside your environment. Reuse it for G-Eval or configure a separate local judge with `role_models`. Tavily sends search queries and extraction URLs to an external service. For an isolated run, use a local search adapter or a set of approved excerpts via `StaticSearch`.

```python
from research_swarm import ModelSpec, ResearchSwarm, SearchHit, StaticSearch

local = ModelSpec("openai/my-local-model", api_base="http://127.0.0.1:8080/v1")
search = StaticSearch([
    SearchHit("https://example.org/policy", "Policy excerpt", "Replace with a real source excerpt.")
])
swarm = ResearchSwarm(local, search_provider=search, role_models={"judge": local})
```

For isolated deployments, set these before importing the provider packages and enforce egress restrictions at the network layer:

```sh
export LITELLM_OFFLINE_MODE=true
export LITELLM_LOCAL_MODEL_COST_MAP=true
export DEEPEVAL_TELEMETRY_OPT_OUT=1
```

Small local models need to produce reliable JSON to plan, draft and grade a report. Native model tool calling is optional. The app performs search through the configured adapter.

## Completion, audit and limits

- The library checks that each planned objective has findings with recorded evidence IDs. G-Eval separately scores task coverage, grounding and relevance/coherence. Judge scores are model judgments. Validate important claims against the sources.
- A run retries with follow-up searches and revisions when checks fail. It ends as `completed`, `incomplete` or `failed`. An incomplete result gives the best available draft or evidence, gaps, and a stop reason.
- Use `Limits` for per-attempt deadlines, rounds, concurrency and call limits. Optional `max_cost_usd` stops new work based on known model costs recorded so far. In-flight calls, unpriced models, Tavily fees and judge costs can make actual spend higher. Set provider-side budgets if you need a hard spending cap.
- Use `swarm.resume(run_id)` or `await swarm.aresume(run_id)` with the same persistent store after extending limits or fixing a provider. Evidence and audit history are retained. If a process dies while holding a run, it becomes resumable when its lease expires.
- Audit events record stage names, actor IDs, searches, citations, model usage, evaluation outcomes and failures. Credentials and common secret patterns are redacted. Raw model responses and private reasoning are excluded. Search results are treated as untrusted evidence.

## Test locally

```sh
python -m pip install '.[api,test]'
LITELLM_OFFLINE_MODE=true LITELLM_LOCAL_MODEL_COST_MAP=true \
  DEEPEVAL_TELEMETRY_OPT_OUT=1 python -m pytest -q
```

The test suite uses deterministic adapters and provider fixtures. Live research requires your own model endpoint or provider key and, when using Tavily, a search key.

MIT licensed.
