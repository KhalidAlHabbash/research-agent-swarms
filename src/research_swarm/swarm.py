"""Research Swarm's synchronous and asynchronous public entry points."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Coroutine, Iterator, Mapping
from pathlib import Path
from typing import TypeVar

from .engine import Engine
from .models import Evaluator, Limits, LLMProvider, ModelSpec, ResearchResult, SearchProvider, redact
from .providers import GEvalEvaluator, LiteLLMClient, TavilySearch
from .store import SQLiteStore

_ROLES = ("orchestrator", "researcher", "synthesizer", "judge")
_T = TypeVar("_T")


def _require_sync_context() -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError("Use the asynchronous ResearchSwarm methods inside an event loop.")


def _sync(coroutine: Coroutine[None, None, _T]) -> _T:
    try:
        _require_sync_context()
    except RuntimeError:
        coroutine.close()
        raise
    return asyncio.run(coroutine)


class ResearchSwarm:
    def __init__(
        self,
        model: str | ModelSpec,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        search_provider: str | SearchProvider = "tavily",
        llm: LLMProvider | None = None,
        evaluator: Evaluator | None = None,
        role_models: Mapping[str, str | ModelSpec] | None = None,
        limits: Limits | None = None,
        store: SQLiteStore | str | Path | None = None,
    ) -> None:
        if isinstance(model, ModelSpec) and (api_base is not None or api_key is not None):
            raise ValueError("Set api_base and api_key on the supplied ModelSpec")
        self.model = model if isinstance(model, ModelSpec) else ModelSpec(model, api_base, api_key)
        self.models = dict.fromkeys(_ROLES, self.model)
        for role, spec in (role_models or {}).items():
            if role not in _ROLES:
                raise ValueError(f"Unknown model role: {role}")
            self.models[role] = ModelSpec(spec) if isinstance(spec, str) else spec
        if isinstance(search_provider, str):
            if search_provider != "tavily":
                raise ValueError("Set search_provider='tavily' or pass a search adapter")
            search_provider = TavilySearch()
        self.store = store if isinstance(store, SQLiteStore) else SQLiteStore(store if store is not None else ":memory:")
        self.limits = limits if limits is not None else Limits()
        self.engine = Engine(
            store=self.store,
            llm=llm if llm is not None else LiteLLMClient(),
            search=search_provider,
            evaluator=evaluator if evaluator is not None else GEvalEvaluator(),
            models=self.models,
            limits=self.limits,
        )
        self._secrets = tuple(spec.api_key for spec in self.models.values() if spec.api_key)

    def new_run(self, task: str, *, model_alias: str | None = None) -> str:
        if not isinstance(task, str) or not task.strip() or len(task) > 20_000:
            raise ValueError("Task must contain between 1 and 20,000 characters")
        snapshot = self.store.create(redact(task.strip(), self._secrets), model_alias or self.model.model)
        return snapshot["id"]

    async def execute(self, run_id: str, *, resume: bool = False) -> ResearchResult:
        snapshot = await self.engine.execute(run_id, resume=resume)
        return ResearchResult.from_snapshot(snapshot)

    def get_result(self, run_id: str) -> ResearchResult:
        return ResearchResult.from_snapshot(self.store.get(run_id))

    def audit(self, run_id: str, *, after: int = 0) -> list[dict]:
        return self.store.events(run_id, after=after)

    async def arun(self, task: str) -> ResearchResult:
        return await self.execute(self.new_run(task))

    def run(self, task: str) -> ResearchResult:
        return _sync(self.arun(task))

    async def aresume(self, run_id: str) -> ResearchResult:
        return await self.execute(run_id, resume=True)

    def resume(self, run_id: str) -> ResearchResult:
        return _sync(self.aresume(run_id))

    async def astream(self, task: str) -> AsyncIterator[dict]:
        """Start a run and stream persisted events. Closing the iterator checkpoints it."""
        run_id = self.new_run(task)
        worker = asyncio.create_task(self.execute(run_id))
        cursor = 0
        try:
            while True:
                for event in self.audit(run_id, after=cursor):
                    cursor = event["seq"]
                    yield event
                if worker.done():
                    await worker
                    for event in self.audit(run_id, after=cursor):
                        yield event
                    break
                await asyncio.wait({worker}, timeout=0.05)
        finally:
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    def stream(self, task: str) -> Iterator[dict]:
        _require_sync_context()
        with asyncio.Runner() as runner:
            events = self.astream(task)
            try:
                while True:
                    try:
                        yield runner.run(anext(events))
                    except StopAsyncIteration:
                        break
            finally:
                runner.run(events.aclose())
