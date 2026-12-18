"""Command-line access to local research runs and the optional HTTP server."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sys

from .models import Limits, ModelSpec, SearchHit
from .providers import StaticSearch
from .store import RunConflict, RunNotFound, SQLiteStore
from .swarm import ResearchSwarm


def _model_options(parser: argparse.ArgumentParser, *, multiple: bool = False) -> None:
    if multiple:
        parser.add_argument(
            "--model", action="append", required=True, metavar="ALIAS=LITELLM_MODEL",
            help="Register a model alias. Repeat to enable model selection.",
        )
    else:
        parser.add_argument("--model", required=True, help="LiteLLM model identifier.")
    parser.add_argument("--api-base", help="Custom endpoint for the configured model(s).")
    parser.add_argument("--judge", help="Separate LiteLLM judge model identifier.")
    parser.add_argument("--judge-base", help="Custom endpoint for the separate judge.")
    parser.add_argument("--offline-sources", type=Path, help="JSON list of URL, title, and excerpt objects.")
    parser.add_argument("--timeout", type=float, default=180, help="Run deadline in seconds.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="research-swarm")
    parser.add_argument("--db", type=Path, default=Path("research-swarms.sqlite3"))
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Start research and print a report.")
    run.add_argument("task")
    run.add_argument("--live", action="store_true", help="Print agent events to stderr.")
    _model_options(run)
    resume = commands.add_parser("resume", help="Continue a checkpointed run.")
    resume.add_argument("run_id")
    _model_options(resume)
    for name in ("show", "audit"):
        command = commands.add_parser(name)
        command.add_argument("run_id")
    serve = commands.add_parser("serve", help="Serve the dashboard and HTTP API.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    _model_options(serve, multiple=True)
    return parser


def _swarm(model: str, args: argparse.Namespace, store: SQLiteStore) -> ResearchSwarm:
    key = os.getenv("RESEARCH_MODEL_API_KEY")
    role_models = {}
    if args.judge:
        role_models["judge"] = ModelSpec(args.judge, args.judge_base, os.getenv("RESEARCH_JUDGE_API_KEY"))
    elif args.judge_base:
        raise ValueError("--judge-base requires --judge")
    search = "tavily"
    if args.offline_sources:
        entries = json.loads(args.offline_sources.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            raise ValueError("Offline sources must be a JSON list")
        search = StaticSearch(SearchHit(**entry) for entry in entries)
    return ResearchSwarm(
        ModelSpec(model, args.api_base, key),
        search_provider=search,
        role_models=role_models,
        store=store,
        limits=Limits(timeout_seconds=args.timeout),
    )


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        with closing(SQLiteStore(args.db)) as store:
            if args.command == "audit":
                for event in store.events(args.run_id):
                    print(json.dumps(event, ensure_ascii=False))
                return 0
            if args.command == "show":
                from .models import ResearchResult

                print(ResearchResult.from_snapshot(store.get(args.run_id)).markdown, end="")
                return 0
            if args.command == "serve":
                try:
                    import uvicorn

                    from .api import create_app
                except ImportError:
                    parser.error("Install the package with the [api] extra to use serve.")
                models = {}
                for value in args.model:
                    alias, separator, model = value.partition("=")
                    if not separator or not alias or not model or alias in models:
                        parser.error("Use --model ALIAS=LITELLM_MODEL with a unique alias.")
                    models[alias] = _swarm(model, args, store)
                uvicorn.run(create_app(models), host=args.host, port=args.port)
                return 0
            swarm = _swarm(args.model, args, store)
            if args.command == "resume":
                if store.get(args.run_id)["model"] != swarm.model.model:
                    parser.error("Use the same --model identifier as the original CLI run.")
                result = swarm.resume(args.run_id)
            elif args.live:
                run_id = None
                for event in swarm.stream(args.task):
                    run_id = event["run_id"]
                    print(f"{event['actor']}: {event['kind']}", file=sys.stderr)
                if run_id is None:
                    raise RuntimeError("Run ended before emitting an event")
                result = swarm.get_result(run_id)
            else:
                result = swarm.run(args.task)
            print(f"Run ID: {result.id}", file=sys.stderr)
            print(result.markdown, end="")
            return 0 if result.status == "completed" else 1
    except (RunNotFound, RunConflict, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
