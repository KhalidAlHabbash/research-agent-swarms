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

## Configure Tavily and models

```sh
cp .env.example .env
```

Set `TAVILY_API_KEY` for web search and `RESEARCH_MODEL` to a full LiteLLM model ID. Set the matching provider credential in `.env`. For a custom endpoint, use `RESEARCH_MODEL_API_BASE` and, if it requires authentication, `RESEARCH_MODEL_API_KEY`.

### NVIDIA NIM

For NVIDIA-hosted NIM, set `NVIDIA_NIM_API_KEY` and use `nvidia_nim/<catalog-model-id>` for `RESEARCH_MODEL`. Copy the model ID from the NVIDIA catalog, including its namespace. LiteLLM supplies the hosted endpoint by default. Use the same prefix for an optional hosted judge or dashboard model aliases. [LiteLLM NVIDIA NIM configuration](https://docs.litellm.ai/docs/providers/nvidia_nim)

For self-hosted NIM, set `RESEARCH_MODEL` to `openai/<served-model-id>` and point `RESEARCH_MODEL_API_BASE` at your deployment's base URL, for example `http://127.0.0.1:8000/v1`. You can get the served model ID from `GET /v1/models`. Set `RESEARCH_MODEL_API_KEY` if your endpoint requires authentication. [NVIDIA NIM API reference](https://docs.nvidia.com/nim/large-language-models/reference/api-reference)

Set `RESEARCH_SYNTHESIZER_MODEL` to a full LiteLLM model ID to use a separate model for drafting and revising the report. Leave it blank to use the run's main model. A separate synthesizer uses its own provider's endpoint and credentials. This setting applies to CLI and dashboard runs.

Set `RESEARCH_JUDGE_MODEL` to use a separate judge, with `RESEARCH_JUDGE_API_BASE` and `RESEARCH_JUDGE_API_KEY` available for a custom judge endpoint. Otherwise the research model also evaluates the report.

The CLI loads `.env` from the directory where you run it. For each setting, explicit CLI flags take precedence over exported environment variables, which take precedence over `.env`. Git ignores `.env`.

## Run a task

```sh
research-swarm run "Compare battery recycling policies in France and Germany."
```

When embedding the library, load the file in your application and pass your model settings explicitly.

```python
import os

from dotenv import load_dotenv
from research_swarm import ModelSpec, ResearchSwarm, SQLiteStore

load_dotenv(".env")
store = SQLiteStore("research.sqlite3")
swarm = ResearchSwarm(
    model=ModelSpec(
        os.environ["RESEARCH_MODEL"],
        os.getenv("RESEARCH_MODEL_API_BASE") or None,
        os.getenv("RESEARCH_MODEL_API_KEY") or None,
    ),
    store=store,
)
result = swarm.run("Compare battery recycling policies in France and Germany.")
print(result.markdown)
print(result.status, result.id)
print(result.evaluations)
print(swarm.audit(result.id))
```

Use `await swarm.arun(task)` inside an async application. To drive your own UI, iterate `swarm.stream(task)` or `swarm.astream(task)`, then load the result using the run ID in each event. Use `result.to_dict()` for structured JSON.

`role_models` can override the `orchestrator`, `researcher`, `synthesizer` and `judge` models. An independent judge is useful when the research model’s own reports are being assessed. Supply a `ModelSpec` for roles that need a custom endpoint or credentials.

## Start the API and dashboard

To list multiple models in the dashboard, set `RESEARCH_MODELS` to a comma-separated list of `alias=LiteLLM-model` entries in `.env`. With only `RESEARCH_MODEL` set, its dashboard alias is `default`. Custom model endpoint and key settings apply to all aliases. Repeat `--model alias=LiteLLM-model` to supply a different list for one server launch.

```sh
research-swarm serve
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

Set run limits in `.env` for `run`, `resume`, and `serve`. The defaults are listed in `.env.example`. `RESEARCH_TIMEOUT_SECONDS` sets the overall deadline for each attempt (180 seconds). The `--timeout` flag overrides it. `RESEARCH_CALL_TIMEOUT_SECONDS` sets the timeout for each model call and for the judge's full evaluation across all rubrics (35 seconds). Restart the dashboard server after changing its settings.

- The library checks that each planned objective has findings with recorded evidence IDs. G-Eval separately scores task coverage, grounding and relevance/coherence. Judge scores are model judgments. Validate important claims against the sources.
- A run retries with follow-up searches and revisions when checks fail. It ends as `completed`, `incomplete` or `failed`. An incomplete result gives the best available draft or evidence, gaps, and a stop reason.
- Set `RESEARCH_MAX_COST_USD` to stop new work based on known model costs recorded so far. It is disabled by default. In-flight calls, unpriced models, Tavily fees and judge costs can make actual spend higher. Set provider-side budgets if you need a hard spending cap. In the Python API, pass a `Limits` object to configure the same controls.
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
