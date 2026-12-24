"""Command-line access to local research runs and the optional HTTP server."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from .models import Limits, ModelSpec, SearchHit
from .providers import StaticSearch
from .store import RunConflict, RunNotFound, SQLiteStore
from .swarm import ResearchSwarm


def _model_options(parser: argparse.ArgumentParser, *, multiple: bool = False) -> None:
    if multiple:
        parser.add_argument(
            "--model", action="append", metavar="ALIAS=LITELLM_MODEL",
            help="Register a model alias. Repeat to replace the RESEARCH_MODELS list.",
        )
    else:
        model = os.getenv("RESEARCH_MODEL") or None
        parser.add_argument(
            "--model", default=model, required=model is None,
            help="LiteLLM model identifier. Defaults to RESEARCH_MODEL.",
        )
    parser.add_argument(
        "--api-base", default=os.getenv("RESEARCH_MODEL_API_BASE") or None,
        help="Custom model endpoint. Defaults to RESEARCH_MODEL_API_BASE.",
    )
    parser.add_argument(
        "--judge", default=os.getenv("RESEARCH_JUDGE_MODEL") or None,
        help="Separate LiteLLM judge model. Defaults to RESEARCH_JUDGE_MODEL.",
    )
    parser.add_argument(
        "--judge-base", default=os.getenv("RESEARCH_JUDGE_API_BASE") or None,
        help="Custom judge endpoint. Defaults to RESEARCH_JUDGE_API_BASE.",
    )
    parser.add_argument("--offline-sources", type=Path, help="JSON list of URL, title, and excerpt objects.")
    parser.add_argument(
        "--timeout", type=float,
        help="Run deadline in seconds. Overrides RESEARCH_TIMEOUT_SECONDS.",
    )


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


def _run_limits(timeout: float | None) -> Limits:
    settings = {
        "timeout_seconds": float,
        "call_timeout_seconds": float,
        "max_rounds": int,
        "max_agents": int,
        "max_workers": int,
        "max_model_calls": int,
        "max_searches": int,
        "max_results_per_search": int,
        "max_cost_usd": float,
    }
    overrides: dict[str, int | float] = {}
    if timeout is not None:
        overrides["timeout_seconds"] = timeout
        del settings["timeout_seconds"]

    for field, convert in settings.items():
        variable = f"RESEARCH_{field.upper()}"
        value = os.getenv(variable)
        if value:
            try:
                overrides[field] = convert(value)
            except ValueError as exc:
                expected = "an integer" if convert is int else "a number"
                raise ValueError(f"{variable} must be {expected}.") from exc

    return Limits(**overrides)


def _swarm(
    model: str, args: argparse.Namespace, store: SQLiteStore, limits: Limits | None,
) -> ResearchSwarm:
    key = os.getenv("RESEARCH_MODEL_API_KEY")
    role_models = {}
    synthesizer = os.getenv("RESEARCH_SYNTHESIZER_MODEL", "").strip()
    if synthesizer:
        role_models["synthesizer"] = ModelSpec(synthesizer)
    if args.judge:
        role_models["judge"] = ModelSpec(args.judge, args.judge_base, os.getenv("RESEARCH_JUDGE_API_KEY"))
    elif args.judge_base:
        raise ValueError("A judge endpoint requires --judge or RESEARCH_JUDGE_MODEL.")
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
        limits=limits,
    )


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path(".env"), override=False)
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        limits = _run_limits(args.timeout) if hasattr(args, "timeout") else None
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
                selections = args.model
                if not selections:
                    configured = os.getenv("RESEARCH_MODELS")
                    default = os.getenv("RESEARCH_MODEL")
                    if configured:
                        selections = [value.strip() for value in configured.split(",")]
                    elif default:
                        selections = [f"default={default}"]
                    else:
                        parser.error("Set RESEARCH_MODELS or RESEARCH_MODEL, or supply --model.")
                models = {}
                for value in selections:
                    alias, separator, model = value.partition("=")
                    if not separator or not alias or not model or alias in models:
                        parser.error("Use ALIAS=LITELLM_MODEL with a unique alias for --model or RESEARCH_MODELS.")
                    models[alias] = _swarm(model, args, store, limits)
                uvicorn.run(create_app(models), host=args.host, port=args.port)
                return 0
            swarm = _swarm(args.model, args, store, limits)
            if args.command == "resume":
                if store.get(args.run_id)["model"] != swarm.model.model:
                    parser.error("Set --model or RESEARCH_MODEL to the original CLI run's model identifier.")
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
