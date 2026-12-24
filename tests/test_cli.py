import os
from types import SimpleNamespace

import pytest

from research_swarm.cli import main
from research_swarm.models import ModelSpec
from research_swarm.swarm import ResearchSwarm


@pytest.fixture(autouse=True)
def isolated_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", {
        name: value for name, value in os.environ.items()
        if not name.startswith(("RESEARCH_", "TAVILY_", "OPENROUTER_", "PYTHON_DOTENV_"))
    })


def test_run_loads_models_and_provider_keys_from_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "RESEARCH_MODEL=openai/from-file\n"
        "RESEARCH_MODEL_API_BASE=http://127.0.0.1:8080/v1\n"
        "RESEARCH_MODEL_API_KEY=file-model-key\n"
        "RESEARCH_JUDGE_MODEL=openai/judge\n"
        "RESEARCH_JUDGE_API_BASE=http://127.0.0.1:8081/v1\n"
        "RESEARCH_JUDGE_API_KEY=file-judge-key\n"
        "TAVILY_API_KEY=file-tavily-key\n"
        "OPENROUTER_API_KEY=file-provider-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TAVILY_API_KEY", "shell-tavily-key")
    monkeypatch.setenv("RESEARCH_MODEL_API_KEY", "shell-model-key")
    selected = []

    def run(swarm, task):
        selected.append((swarm.model, swarm.models["judge"]))
        assert os.environ["TAVILY_API_KEY"] == "shell-tavily-key"
        assert os.environ["OPENROUTER_API_KEY"] == "file-provider-key"
        return SimpleNamespace(id="test", markdown="Report", status="completed")

    monkeypatch.setattr(ResearchSwarm, "run", run)

    assert main(["run", "task"]) == 0
    assert main(["run", "task", "--model", "openai/from-flag"]) == 0
    judge = ModelSpec("openai/judge", "http://127.0.0.1:8081/v1", "file-judge-key")
    assert selected == [
        (ModelSpec("openai/from-file", "http://127.0.0.1:8080/v1", "shell-model-key"), judge),
        (ModelSpec("openai/from-flag", "http://127.0.0.1:8080/v1", "shell-model-key"), judge),
    ]


@pytest.mark.parametrize(
    ("configuration", "flags", "aliases"),
    [
        ("RESEARCH_MODEL=openai/one", [], ["default"]),
        ("RESEARCH_MODELS=first=openai/one, second=openai/two", [], ["first", "second"]),
        ("RESEARCH_MODELS=first=openai/one", ["--model", "override=openai/two"], ["override"]),
    ],
)
def test_serve_registers_configured_models(tmp_path, monkeypatch, configuration, flags, aliases):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    uvicorn = pytest.importorskip("uvicorn")
    from fastapi.testclient import TestClient

    (tmp_path / ".env").write_text(configuration + "\n", encoding="utf-8")
    registered = []

    def serve(app, **kwargs):
        with TestClient(app) as client:
            response = client.get("/models")
            assert response.status_code == 200
            registered.extend(response.json()["models"])

    monkeypatch.setattr(uvicorn, "run", serve)

    assert main(["serve", *flags]) == 0
    assert registered == aliases
