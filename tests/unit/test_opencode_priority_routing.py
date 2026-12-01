"""Priority chains through the fallbacks map, and per-subagent default seats.

The owner's order for the Kimi and Qwen seats (2026-11-30) is OpenCode Go, then
Ollama, then OpenRouter. config.yaml writes it as a chain through ``fallbacks:``,
``opencode-kimi -> ollama-kimi -> moonshotai/kimi-k3.1-pro``, so a failover may fail
over in turn. Research runs take Sonar in place of the Qwen seat through
``defaults.providers_by_subagent``.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import yaml
from click.testing import Result
from typer.testing import CliRunner

from llm_council.cli.main import _default_providers_for, app
from llm_council.engine.orchestrator import CouncilResult, Orchestrator, OrchestratorConfig
from llm_council.providers.base import (
    DoctorResult,
    GenerateRequest,
    GenerateResponse,
    ProviderAdapter,
    ProviderCapabilities,
)
from llm_council.providers.ollama import OllamaKimiProvider
from llm_council.providers.openrouter import OpenRouterProvider

SPENT = (
    "OpenCode Go usage limit reached: the plan does not include more usage until the "
    "weekly limit (resets 2026-12-07T00:00:00.000Z) resets (HTTP 429)"
)
REJECTED = "Client error '401 Unauthorized' for url 'https://ollama.com/v1/chat/completions'"
RATE_LIMITED = "Client error '429 Too Many Requests' for url 'https://opencode.ai/inference/go'"
PERSISTENT_429 = "Client error '429 Too Many Requests' for url 'https://openrouter.ai/api/v1'"
CHAIN = {"opencode-kimi": "ollama-kimi", "ollama-kimi": "moonshotai/kimi-k3.1-pro"}
RESEARCH = [
    "claude",
    "codex",
    "google/gemini-4-carbon",
    "opencode-kimi",
    "perplexity/sonar-pro",
]
DEFAULTS = {
    "providers": ["claude", "codex", "google/gemini-4-carbon", "opencode-kimi", "opencode-qwen"],
    "providers_by_subagent": {
        "researcher": [
            "claude",
            "codex",
            "google/gemini-4-carbon",
            "opencode-kimi",
            "perplexity/sonar-pro",
        ]
    },
}


class Answering(ProviderAdapter):
    """A provider that answers and keeps every request it was sent."""

    name: ClassVar[str] = "answering"
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities(
        streaming=False,
        tool_use=False,
        structured_output=False,
        multimodal=False,
        max_tokens=4096,
    )

    def __init__(self) -> None:
        self.requests: list[GenerateRequest] = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        return GenerateResponse(text="answered")

    async def supports(self, capability: str) -> bool:
        return False

    async def doctor(self) -> DoctorResult:
        return DoctorResult(ok=True, message="ok")


def _dead(message: str) -> MagicMock:
    adapter = MagicMock()
    adapter.generate = AsyncMock(side_effect=RuntimeError(message))
    return adapter


def _orchestrator(fallbacks: dict[str, str]) -> Orchestrator:
    config = OrchestratorConfig(enable_graceful_degradation=True, fallback_providers=fallbacks)
    with patch("llm_council.engine.orchestrator.get_registry") as mock_reg:
        mock_reg.return_value = MagicMock()
        mock_reg.return_value.get_provider.return_value = MagicMock()
        orchestrator = Orchestrator(providers=["opencode-kimi"], config=config)
    orchestrator._execution_plan = {}
    return orchestrator


async def _call_seat(
    orchestrator: Orchestrator,
    adapters: dict[str, object],
    *,
    remaining_providers: int = 0,
    seat_error: str = SPENT,
    phase: str = "draft",
) -> GenerateResponse:
    def build(names: list[str]) -> tuple[dict[str, object], dict[str, str]]:
        # A failover loop would spin forever with asyncio.sleep patched out; stop it here.
        assert instantiate.call_count <= 3, "failover loop"
        return {names[0]: adapters[names[0]]}, {}

    instantiate = MagicMock(side_effect=build)
    with (
        patch("asyncio.sleep", new_callable=AsyncMock),
        patch.object(orchestrator, "_instantiate_providers", instantiate),
    ):
        try:
            return await orchestrator._call_provider(
                "opencode-kimi",
                _dead(seat_error),
                GenerateRequest(prompt="hi", model="kimi-k3.1-pro"),
                phase=phase,
                remaining_providers=remaining_providers,
            )
        finally:
            adapters["built"] = [call.args[0][0] for call in instantiate.call_args_list]


@pytest.mark.asyncio
async def test_a_seat_walks_its_chain_until_one_answers() -> None:
    orchestrator = _orchestrator(CHAIN)
    openrouter = Answering()
    adapters: dict[str, object] = {
        "ollama-kimi": _dead(REJECTED),
        "moonshotai/kimi-k3.1-pro": openrouter,
    }

    response = await _call_seat(orchestrator, adapters)

    assert response.text == "answered"
    assert adapters["built"] == ["ollama-kimi", "moonshotai/kimi-k3.1-pro"]
    # The last hop is asked for its own model, not the seat's.
    assert openrouter.requests[0].model == "moonshotai/kimi-k3.1-pro"
    # Both hops are reported, each under the seat the caller asked for.
    assert [
        (hop["seat"], hop["seat_model"], hop["provider"])
        for hop in orchestrator._execution_plan["failovers"]
    ] == [
        ("opencode-kimi", "kimi-k3.1-pro", "ollama-kimi"),
        ("opencode-kimi", "kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro"),
    ]
    assert orchestrator._effective_providers == {"draft:opencode-kimi": "moonshotai/kimi-k3.1-pro"}
    errors = orchestrator._reported_provider_errors()
    assert errors is not None and set(errors) == {"opencode-kimi"}
    assert "ollama-kimi" in errors["opencode-kimi"]
    assert "moonshotai/kimi-k3.1-pro" in errors["opencode-kimi"]


@pytest.mark.asyncio
async def test_a_chain_stops_when_its_next_hop_answers() -> None:
    """The first hop that answers ends the chain: OpenRouter is not called after Ollama."""
    orchestrator = _orchestrator(CHAIN)
    adapters: dict[str, object] = {"ollama-kimi": Answering()}

    response = await _call_seat(orchestrator, adapters)

    assert response.text == "answered"
    assert adapters["built"] == ["ollama-kimi"]
    assert len(orchestrator._execution_plan["failovers"]) == 1


@pytest.mark.asyncio
async def test_a_later_hop_keeps_its_own_retry_budget() -> None:
    """A transient failure on a hop is retried on that hop; the chain moves on only after.

    The seat spends its whole retry budget on rate limits first, so a budget shared by
    the seat and its hops would leave the hop no retry at all.
    """
    orchestrator = _orchestrator(CHAIN)
    ollama = MagicMock()
    ollama.generate = AsyncMock(
        side_effect=[
            RuntimeError("Client error '429 Too Many Requests' for url 'https://ollama.com/v1'"),
            GenerateResponse(text="answered after a retry"),
        ]
    )
    adapters: dict[str, object] = {"ollama-kimi": ollama}

    response = await _call_seat(orchestrator, adapters, seat_error=RATE_LIMITED)

    assert response.text == "answered after a retry"
    assert ollama.generate.await_count == 2
    assert adapters["built"] == ["ollama-kimi"]
    assert len(orchestrator._execution_plan["failovers"]) == 1


@pytest.mark.asyncio
async def test_a_cyclic_map_stops_instead_of_ping_ponging() -> None:
    """Each provider serves once per call, so a loop that skips the seat still ends."""
    orchestrator = _orchestrator({**CHAIN, "moonshotai/kimi-k3.1-pro": "ollama-kimi"})
    adapters: dict[str, object] = {
        "ollama-kimi": _dead(REJECTED),
        "moonshotai/kimi-k3.1-pro": _dead("Client error '401 Unauthorized' from OpenRouter"),
    }

    with pytest.raises(RuntimeError, match="401 Unauthorized' from OpenRouter"):
        await _call_seat(orchestrator, adapters)

    assert adapters["built"] == ["ollama-kimi", "moonshotai/kimi-k3.1-pro"]


def test_a_research_run_takes_its_own_seats() -> None:
    research = DEFAULTS["providers_by_subagent"]["researcher"]

    assert _default_providers_for(DEFAULTS, "researcher") == research


def test_other_subagents_keep_the_default_seats() -> None:
    assert _default_providers_for(DEFAULTS, "critic") == DEFAULTS["providers"]


@pytest.mark.parametrize("entry", [None, [], "claude,codex", ["claude", ""], ["claude", 3]])
def test_a_malformed_entry_falls_back_to_the_default_seats(entry: object) -> None:
    defaults = {**DEFAULTS, "providers_by_subagent": {"researcher": entry}}

    assert _default_providers_for(defaults, "researcher") == DEFAULTS["providers"]


def test_without_any_providers_the_historic_default_holds() -> None:
    assert _default_providers_for({}, "researcher") == ["openrouter"]


def test_a_dry_run_names_the_seats_each_subagent_gets(isolated_home) -> None:
    config_file = isolated_home / ".config" / "llm-council" / "config.yaml"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump({"defaults": DEFAULTS}), encoding="utf-8")
    runner = CliRunner()

    research = runner.invoke(app, ["run", "researcher", "Survey X", "--dry-run"])
    review = runner.invoke(app, ["run", "critic", "Review X", "--dry-run"])
    flagged = runner.invoke(
        app, ["run", "researcher", "Survey X", "--dry-run", "--providers", "claude,codex"]
    )

    assert research.exit_code == 0, research.output
    assert "perplexity/sonar-pro" in research.output
    assert "opencode-qwen" not in research.output
    assert review.exit_code == 0, review.output
    assert "opencode-qwen" in review.output
    assert "perplexity/sonar-pro" not in review.output
    # An explicit --providers still wins over both lists. The research list also starts
    # with "claude, codex", so only the whole line tells the two apart.
    assert flagged.exit_code == 0, flagged.output
    assert "  Providers: claude, codex" in flagged.output.splitlines()
    assert "perplexity/sonar-pro" not in flagged.output


@pytest.mark.asyncio
@pytest.mark.parametrize("hop", ["truncated", "keyless"])
async def test_a_failing_middle_hop_hands_over_while_other_seats_remain(
    hop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With other seats still drafting, an unclassified failure would drop the seat
    before its last hop. A synthesis answer the ceiling cut before its JSON object
    closed, and Ollama's missing key, must hand over at once instead, without a retry
    on the hop. A cut free-text answer is kept and marks the run degraded (owner,
    2026-12-01)."""
    calls: list[GenerateRequest] = []
    if hop == "truncated":

        async def cut(self: object, request: GenerateRequest) -> GenerateResponse:
            calls.append(request)
            return GenerateResponse(
                text='{"half": "an ans', finish_reason="length", model="kimi-k3"
            )

        monkeypatch.setattr(OpenRouterProvider, "generate", cut)
        ollama = OllamaKimiProvider(api_key="offline-test")
    else:
        monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
        offline = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
        ollama = OllamaKimiProvider(http_client=offline)
    orchestrator = _orchestrator(CHAIN)
    openrouter = Answering()
    adapters: dict[str, object] = {"ollama-kimi": ollama, "moonshotai/kimi-k3.1-pro": openrouter}

    response = await _call_seat(
        orchestrator,
        adapters,
        remaining_providers=4,
        phase="synthesis" if hop == "truncated" else "draft",
    )

    assert response.text == "answered"
    assert adapters["built"] == ["ollama-kimi", "moonshotai/kimi-k3.1-pro"]
    if hop == "truncated":
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_a_chain_failing_on_a_hop_that_is_also_a_seat_blames_only_its_own_seat() -> None:
    """The moonshot seat drafted fine; the opencode seat's chain died on the same name."""
    config = OrchestratorConfig(enable_graceful_degradation=True, fallback_providers=CHAIN)
    with patch("llm_council.engine.orchestrator.get_registry") as registry:
        registry.return_value = MagicMock()
        registry.return_value.get_provider.return_value = MagicMock()
        orchestrator = Orchestrator(
            providers=["opencode-kimi", "moonshotai/kimi-k3.1-pro"], config=config
        )
    orchestrator._execution_plan = {}
    moonshot_seat = Answering()
    orchestrator._providers = {
        "opencode-kimi": _dead(SPENT),
        "moonshotai/kimi-k3.1-pro": moonshot_seat,
    }
    orchestrator._provider_init_errors = {}
    hops = {"ollama-kimi": _dead(REJECTED), "moonshotai/kimi-k3.1-pro": _dead(PERSISTENT_429)}

    def build(names: list[str]) -> tuple[dict[str, object], dict[str, str]]:
        return {names[0]: hops[names[0]]}, {}

    with (
        patch("asyncio.sleep", new_callable=AsyncMock),
        patch.object(orchestrator, "_instantiate_providers", side_effect=build),
    ):
        await orchestrator._call_provider(
            "moonshotai/kimi-k3.1-pro",
            moonshot_seat,
            GenerateRequest(prompt="hi", model="moonshotai/kimi-k3.1-pro"),
            phase="draft",
        )
        with pytest.raises(RuntimeError):
            await orchestrator._call_provider(
                "opencode-kimi",
                orchestrator._providers["opencode-kimi"],
                GenerateRequest(prompt="hi", model="kimi-k3.1-pro"),
                phase="draft",
            )

    assert set(orchestrator._provider_init_errors) == {"opencode-kimi"}
    critique = await orchestrator._candidate_providers_for_phase("critique")
    assert [name for name, _ in critique] == ["moonshotai/kimi-k3.1-pro"]


def _run_cli(home: Path, argv: list[str]) -> tuple[Result, list[tuple[str, list[str]]]]:
    """Run the CLI with the owner's defaults; record each run's subagent and seats."""
    config_file = home / ".config" / "llm-council" / "config.yaml"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump({"defaults": DEFAULTS}), encoding="utf-8")
    calls: list[tuple[str, list[str]]] = []

    async def fake_run(self: Orchestrator, task: str, subagent: str) -> CouncilResult:
        calls.append((subagent, list(self._configured_provider_names)))
        if subagent == "router":
            output = {"subagent_to_run": "researcher", "reasoning": "routed"}
            return CouncilResult(success=True, output=output, execution_plan={})
        return CouncilResult(success=True, output={"summary": "done"}, execution_plan={})

    with (
        patch.object(Orchestrator, "_initialize_providers", lambda self: None),
        patch.object(Orchestrator, "run", fake_run),
    ):
        result = CliRunner().invoke(app, argv)
    return result, calls


def test_a_routed_research_task_takes_the_research_seats(isolated_home) -> None:
    result, calls = _run_cli(
        isolated_home, ["run", "router", "Survey X", "--route", "--json", "--no-artifacts"]
    )

    assert calls == [("router", DEFAULTS["providers"]), ("researcher", RESEARCH)], result.output


def test_an_explicit_provider_list_holds_for_the_routed_run_too(isolated_home) -> None:
    argv = ["run", "router", "Survey X", "--route", "--json", "--no-artifacts"]
    result, calls = _run_cli(isolated_home, [*argv, "--providers", "claude,codex"])

    assert calls == [("router", ["claude", "codex"]), ("researcher", ["claude", "codex"])], (
        result.output
    )


def test_an_eval_research_case_takes_the_research_seats(isolated_home, tmp_path) -> None:
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(
        yaml.safe_dump(
            {"name": "d", "cases": [{"id": "r", "task": "Survey X", "subagent": "researcher"}]}
        ),
        encoding="utf-8",
    )

    result, calls = _run_cli(isolated_home, ["eval", str(dataset), "--json"])

    assert calls == [("researcher", RESEARCH)], result.output
