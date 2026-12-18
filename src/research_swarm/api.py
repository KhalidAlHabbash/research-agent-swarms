"""Optional HTTP server for a trusted operator with server-configured models."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

try:
    from fastapi import FastAPI, Header, HTTPException, Query, Request
    from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
except ImportError as exc:
    raise ImportError(
        "Install the HTTP server with pip install 'research-agent-swarms[api]'."
    ) from exc

from pydantic import BaseModel, ConfigDict, StringConstraints

from .store import RunConflict, RunNotFound

if TYPE_CHECKING:
    from . import ResearchResult, ResearchSwarm

_TERMINAL = frozenset({"completed", "incomplete", "failed", "cancelled", "interrupted"})
_MAX_CURSOR = 2**63 - 1
_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
_LOGGER = logging.getLogger(__name__)


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12_000)]
    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


def _event_frame(data: dict, *, event: str | None = None, seq: int | None = None) -> str:
    parts = []
    if seq is not None:
        parts.append(f"id: {seq}")
    if event is not None:
        parts.append(f"event: {event}")
    parts.append("data: " + json.dumps(data, ensure_ascii=True, separators=(",", ":")))
    return "\n".join(parts) + "\n\n"


def _starting_cursor(after: int, last_event_id: str | None) -> int:
    if last_event_id is None:
        return after
    try:
        last = int(last_event_id)
    except ValueError as exc:
        raise HTTPException(400, "Last-Event-ID must be a nonnegative integer.") from exc
    if not 0 <= last <= _MAX_CURSOR:
        raise HTTPException(400, "Last-Event-ID is outside the supported range.")
    return max(last, after)


def create_app(models: Mapping[str, ResearchSwarm]) -> FastAPI:
    """Create a REST/SSE server and dashboard using named, preconfigured swarm instances.

    All instances must share a store so runs can be opened by ID after an API
    restart. Store each model under the same alias across restarts to resume
    its runs. Deploy this app on loopback or behind an authenticated gateway.
    """
    registry = dict(models)
    if not registry or any(
        not name or name != name.strip() or len(name) > 200 for name in registry
    ):
        raise ValueError("Configure at least one valid model alias.")
    reader = next(iter(registry.values()))
    if any(swarm.store is not reader.store for swarm in registry.values()):
        raise ValueError("All configured models must share the same store instance.")

    jobs: dict[str, asyncio.Task[None]] = {}
    errors: dict[str, str] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        active = tuple(jobs.values())
        for job in active:
            job.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)

    app = FastAPI(title="Research Agent Swarms", lifespan=lifespan)

    def read(run_id: str) -> ResearchResult:
        try:
            return reader.get_result(run_id)
        except (RunNotFound, KeyError) as exc:
            raise HTTPException(404, "Research run not found.") from exc

    def status_for(run_id: str, result: ResearchResult) -> str:
        if run_id in jobs and result.status in {"incomplete", "failed"}:
            return "running"
        if run_id in errors and result.status not in _TERMINAL:
            return "failed"
        if (
            result.status in {"queued", "running"}
            and run_id not in jobs
            and not reader.store.has_active_runner(run_id)
        ):
            return "interrupted"
        return result.status

    def launch(run_id: str, swarm: ResearchSwarm, *, resume: bool) -> None:
        errors.pop(run_id, None)

        async def worker() -> None:
            try:
                await swarm.execute(run_id, resume=resume)
            except RunConflict:
                _LOGGER.info("A separate worker owns research run %s", run_id)
            except Exception as exc:
                # Provider errors can contain credentials or raw query data.
                errors[run_id] = "The worker stopped unexpectedly. The run can be resumed."
                _LOGGER.error("Research run %s stopped (%s)", run_id, type(exc).__name__)
            finally:
                jobs.pop(run_id, None)

        jobs[run_id] = asyncio.create_task(worker(), name=f"research:{run_id}")

    @app.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(
            Path(__file__).with_name("dashboard.html"),
            media_type="text/html",
            headers={
                **_HEADERS,
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": (
                    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
                ),
            },
        )

    @app.get("/models")
    async def list_models() -> dict:
        return {"models": list(registry)}

    @app.post("/runs", status_code=202)
    async def start_run(request: RunRequest) -> JSONResponse:
        swarm = registry.get(request.model)
        if swarm is None:
            raise HTTPException(422, "Choose a model from GET /models.")
        run_id = swarm.new_run(request.task, model_alias=request.model)
        launch(run_id, swarm, resume=False)
        return JSONResponse(
            {"run_id": run_id, "model": request.model, "status": "queued"},
            status_code=202,
            headers={**_HEADERS, "Location": f"/runs/{run_id}"},
        )

    @app.get("/runs/{run_id}")
    async def get_run(run_id: str) -> JSONResponse:
        outcome = read(run_id)
        document = outcome.to_dict()
        document["markdown"] = outcome.markdown if outcome.report else None
        return JSONResponse({
            "run_id": run_id,
            "task": outcome.task,
            "model": outcome.model,
            "status": status_for(run_id, outcome),
            "result": document,
            "error": errors.get(run_id),
        }, headers=_HEADERS)

    @app.get("/runs/{run_id}/report", response_model=None)
    async def get_report(run_id: str, format: Literal["json", "markdown"] = "json"):
        outcome = read(run_id)
        if not outcome.report:
            raise HTTPException(409, "This run does not have a report yet.")
        if format == "markdown":
            return PlainTextResponse(outcome.markdown, media_type="text/markdown", headers=_HEADERS)
        return JSONResponse({**outcome.to_dict(), "markdown": outcome.markdown}, headers=_HEADERS)

    @app.get("/runs/{run_id}/audit")
    async def get_audit(run_id: str, after: Annotated[int, Query(ge=0, le=_MAX_CURSOR)] = 0) -> JSONResponse:
        read(run_id)
        return JSONResponse(
            {"run_id": run_id, "events": reader.audit(run_id, after=after)},
            headers=_HEADERS,
        )

    @app.get("/runs/{run_id}/events")
    async def stream_events(
        run_id: str,
        request: Request,
        after: Annotated[int, Query(ge=0, le=_MAX_CURSOR)] = 0,
        last_event_id: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        start = _starting_cursor(after, last_event_id)
        read(run_id)

        async def events() -> AsyncIterator[str]:
            cursor = start
            loop = asyncio.get_running_loop()
            heartbeat = loop.time()
            yield ": connected\n\n"
            while not await request.is_disconnected():
                outcome = read(run_id)
                status = status_for(run_id, outcome)
                for item in reader.audit(run_id, after=cursor):
                    cursor = item["seq"]
                    yield _event_frame(item, seq=cursor)
                if status in _TERMINAL:
                    yield _event_frame({"status": status}, event="end")
                    return
                if loop.time() - heartbeat >= 12:
                    heartbeat = loop.time()
                    yield ": heartbeat\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={**_HEADERS, "X-Accel-Buffering": "no"},
        )

    @app.post("/runs/{run_id}/resume", status_code=202)
    async def resume_run(run_id: str) -> JSONResponse:
        outcome = read(run_id)
        if (
            run_id in jobs
            or outcome.status in {"completed", "cancelled"}
            or reader.store.has_active_runner(run_id)
        ):
            raise HTTPException(409, "This run cannot be resumed in its current state.")
        swarm = registry.get(outcome.model)
        if swarm is None:
            raise HTTPException(409, "The run's original model alias is no longer configured.")
        launch(run_id, swarm, resume=True)
        return JSONResponse(
            {"run_id": run_id, "model": outcome.model, "status": "queued"},
            status_code=202,
            headers={**_HEADERS, "Location": f"/runs/{run_id}"},
        )

    return app
