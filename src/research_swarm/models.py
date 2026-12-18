"""Public configuration, provider contracts and research results."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import re
from typing import Any, Protocol
from urllib.parse import urlsplit


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


_SECRET_KEYS = {"api_key", "apikey", "authorization", "password", "secret", "access_token", "cookie"}
_SECRET_TEXT = re.compile(
    r"(?i)(?:\b(?:sk-[\w-]{8,}|tvly-[\w-]{8,}|gh[pousr]_[\w]{8,}|github_pat_[\w_]{8,})\b"
    r"|(?<=Bearer )[\w./+=-]{8,}"
    r"|(?<=[?&])(?:api[_-]?key|token|signature|key|sig)=[^&#\s]+)"
)


def redact(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    """Scrub common credentials and explicitly configured secrets."""
    if isinstance(value, str):
        for secret in sorted(secrets, key=len, reverse=True):
            if len(secret) >= 8:
                value = value.replace(secret, "[redacted]")
            elif secret:
                value = re.sub(rf"(?<![\w-]){re.escape(secret)}(?![\w-])", "[redacted]", value)
        return _SECRET_TEXT.sub("[redacted]", value)
    if isinstance(value, dict):
        return {
            key: "[redacted]" if key.lower().replace("-", "_") in _SECRET_KEYS else redact(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item, secrets) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model: str
    api_base: str | None = None
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty LiteLLM model identifier")
        if self.api_base is not None:
            endpoint = urlsplit(self.api_base)
            if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
                raise ValueError("api_base must be an HTTP(S) endpoint")
            if endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment:
                raise ValueError("Supply model credentials separately from api_base")


@dataclass(frozen=True, slots=True)
class Limits:
    max_rounds: int = 3
    max_agents: int = 4
    max_workers: int = 4
    max_model_calls: int = 30
    max_searches: int = 20
    max_results_per_search: int = 4
    timeout_seconds: float = 180.0
    call_timeout_seconds: float = 35.0
    max_cost_usd: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_rounds", "max_agents", "max_workers", "max_model_calls",
            "max_searches", "max_results_per_search",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("timeout_seconds", "call_timeout_seconds", "max_cost_usd"):
            value = getattr(self, name)
            if name == "max_cost_usd" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    actual_model: str | None = None


@dataclass(frozen=True, slots=True)
class SearchHit:
    url: str
    title: str
    excerpt: str


@dataclass(frozen=True, slots=True)
class Evaluation:
    metric: str
    score: float
    threshold: float
    reason: str

    def __post_init__(self) -> None:
        if not self.metric.strip():
            raise ValueError("Evaluation metric must be named")
        if not 0 <= self.score <= 1 or not 0 <= self.threshold <= 1:
            raise ValueError("Evaluation score and threshold must be between 0 and 1")


class LLMProvider(Protocol):
    async def complete(self, model: ModelSpec, *, system: str, prompt: str) -> Completion: ...


class SearchProvider(Protocol):
    async def search(self, query: str, *, max_results: int) -> list[SearchHit]: ...


class Evaluator(Protocol):
    async def evaluate(
        self, task: str, report: dict, evidence: list[dict], model: ModelSpec,
    ) -> list[Evaluation]: ...


@dataclass(frozen=True, slots=True)
class ResearchResult:
    id: str
    task: str
    model: str
    status: str
    created_at: str
    report: dict | None
    sources: list[dict]
    evaluations: list[dict]
    usage: dict
    gaps: list[str]
    stop_reason: str | None

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> ResearchResult:
        return cls(**{name: deepcopy(snapshot[name]) for name in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return {name: deepcopy(getattr(self, name)) for name in self.__dataclass_fields__}

    @property
    def markdown(self) -> str:
        lines = ["# Research report", "", f"**Task:** {self.task}", "", f"**Status:** {self.status}"]
        if self.report:
            lines.extend(["", "## Executive summary", "", self.report["summary"], "", "## Findings"])
            for finding in self.report["findings"]:
                citations = " ".join(f"[{source_id}]" for source_id in finding["source_ids"])
                lines.append(f"- {finding['text']} {citations}".rstrip())
            if self.report.get("conclusion"):
                lines.extend(["", "## Conclusion", "", self.report["conclusion"]])
            limitations = self.report.get("limitations", [])
            if limitations:
                lines.extend(["", "## Limitations", "", *(f"- {item}" for item in limitations)])
        if self.gaps:
            lines.extend(["", "## Open issues", "", *(f"- {gap}" for gap in self.gaps)])
        if self.stop_reason:
            lines.extend(["", f"**Stop reason:** {self.stop_reason}"])
        if self.sources:
            lines.extend(["", "## Sources", ""])
            lines.extend(f"- [{source['id']}] {source['title']} — {source['url']}" for source in self.sources)
        return "\n".join(lines) + "\n"
