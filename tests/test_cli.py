import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from research_swarm.cli import main
from research_swarm.models import Limits, ModelSpec
from research_swarm.swarm import ResearchSwarm


@pytest.fixture(autouse=True)
def isolated_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", {
        name: value for name, value in os.environ.items()
        if not name.startswith(("RESEARCH_", "TAVILY_", "OPENROUTER_", "PYTHON_DOTENV_"))
    })


@pytest.mark.parametrize("synthesizer", ["", "nvidia_nim/nvidia/test-synthesizer"])
def test_run_loads_models_and_provider_keys_from_dotenv(tmp_path, monkeypatch, synthesizer):
    (tmp_path / ".env").write_text(
        "RESEARCH_MODEL=openai/from-file\n"
        "RESEARCH_MODEL_API_BASE=http://127.0.0.1:8080/v1\n"
        "RESEARCH_MODEL_API_KEY=file-model-key\n"
        f"RESEARCH_SYNTHESIZER_MODEL={synthesizer}\n"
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
        expected_synthesizer = ModelSpec(synthesizer) if synthesizer else swarm.model
        assert swarm.models["synthesizer"] == expected_synthesizer
        assert swarm.limits == Limits()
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


def test_run_loads_limits_and_resume_can_override_timeout(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "RESEARCH_MODEL=openai/from-file\n"
        "RESEARCH_TIMEOUT_SECONDS=240\n"
        "RESEARCH_CALL_TIMEOUT_SECONDS=50.5\n"
        "RESEARCH_MAX_ROUNDS=2\n"
        "RESEARCH_MAX_AGENTS=3\n"
        "RESEARCH_MAX_WORKERS=1\n"
        "RESEARCH_MAX_MODEL_CALLS=24\n"
        "RESEARCH_MAX_SEARCHES=15\n"
        "RESEARCH_MAX_RESULTS_PER_SEARCH=2\n"
        "RESEARCH_MAX_COST_USD=0.5\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RESEARCH_MAX_WORKERS", "2")
    selected = []
    run_ids = []

    def run(swarm, task):
        selected.append(swarm.limits)
        run_ids.append(swarm.new_run(task))
        return SimpleNamespace(id=run_ids[-1], markdown="Report", status="completed")

    def resume(swarm, run_id):
        selected.append(swarm.limits)
        return SimpleNamespace(id=run_id, markdown="Report", status="completed")

    monkeypatch.setattr(ResearchSwarm, "run", run)
    monkeypatch.setattr(ResearchSwarm, "resume", resume)

    assert main(["run", "task"]) == 0
    assert main(["resume", run_ids[0], "--timeout", "120"]) == 0
    expected = Limits(
        max_rounds=2, max_agents=3, max_workers=2, max_model_calls=24,
        max_searches=15, max_results_per_search=2, timeout_seconds=240,
        call_timeout_seconds=50.5, max_cost_usd=0.5,
    )
    assert selected == [expected, replace(expected, timeout_seconds=120)]


@pytest.mark.parametrize(
    ("setting", "value", "error"),
    [
        ("RESEARCH_MAX_WORKERS", "1.5", "RESEARCH_MAX_WORKERS must be an integer"),
        ("RESEARCH_CALL_TIMEOUT_SECONDS", "nan", "call_timeout_seconds must be a finite positive number"),
    ],
)
def test_invalid_limits_are_reported_before_opening_the_database(tmp_path, monkeypatch, capsys, setting, value, error):
    monkeypatch.setenv(setting, value)

    with pytest.raises(SystemExit) as exc:
        main(["run", "task", "--model", "openai/from-flag"])

    assert exc.value.code == 2
    assert error in capsys.readouterr().err
    assert not (tmp_path / "research-swarms.sqlite3").exists()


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
    from research_swarm import api

    (tmp_path / ".env").write_text(
        configuration
        + "\nRESEARCH_SYNTHESIZER_MODEL=nvidia_nim/nvidia/test-synthesizer\n"
        + "RESEARCH_CALL_TIMEOUT_SECONDS=45\nRESEARCH_MAX_COST_USD=\n",
        encoding="utf-8",
    )
    registered = []
    create_app = api.create_app

    def check_configuration(models):
        for swarm in models.values():
            assert swarm.limits == Limits(call_timeout_seconds=45)
            assert swarm.models["synthesizer"] == ModelSpec("nvidia_nim/nvidia/test-synthesizer")
        return create_app(models)

    def serve(app, **kwargs):
        with TestClient(app) as client:
            response = client.get("/models")
            assert response.status_code == 200
            registered.extend(response.json()["models"])

    monkeypatch.setattr(uvicorn, "run", serve)
    monkeypatch.setattr(api, "create_app", check_configuration)

    assert main(["serve", *flags]) == 0
    assert registered == aliases
