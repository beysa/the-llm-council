"""Fixes from the pre-push review of 2026-11-30.

Cut answers, the accounting of refused answers, security-mode seat preferences,
structured failovers and model-count checks.
"""

from __future__ import annotations

from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from llm_council.cli.main import app
from llm_council.council import Council
from llm_council.engine.orchestrator import Orchestrator, OrchestratorConfig
from llm_council.evaluation import (
    EvalCase,
    EvalDataset,
    EvalVariant,
    EvalVariantsFile,
    _merge_variant_config,
    run_eval_comparison,
)
from llm_council.protocol.types import CouncilConfig
from llm_council.providers.base import (
    DoctorResult,
    GenerateRequest,
    GenerateResponse,
    Message,
    ProviderAdapter,
    ProviderCapabilities,
    StructuredOutputConfig,
)
from llm_council.providers.openrouter import create_openrouter_for_model

SEAT = "google/gemini-4-carbon"
FIVE = ["claude", "codex", "google/gemini-4-carbon", "opencode-kimi", "opencode-qwen"]
THREE = ["claude", "codex", "ollama-kimi"]


class Scripted(ProviderAdapter):
    """Answers with one fixed response, keeps every request, offers no structured output."""

    name: ClassVar[str] = "scripted"
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities(structured_output=False)

    def __init__(self, response: GenerateResponse) -> None:
        self.response = response
        self.requests: list[GenerateRequest] = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        return self.response

    async def supports(self, capability: str) -> bool:
        return False

    async def doctor(self) -> DoctorResult:
        return DoctorResult(ok=True, message="ok")


def _orchestrator(providers: list[str], fallbacks: dict[str, str] | None = None) -> Orchestrator:
    config = OrchestratorConfig(
        enable_graceful_degradation=True, fallback_providers=fallbacks or {}
    )
    with patch("llm_council.engine.orchestrator.get_registry") as registry:
        registry.return_value = MagicMock()
        registry.return_value.get_provider.return_value = MagicMock()
        orchestrator = Orchestrator(providers=providers, config=config)
    orchestrator._execution_plan = {}
    return orchestrator


@pytest.mark.asyncio
async def test_a_cut_answer_is_kept_and_named_in_the_warnings() -> None:
    """A free-text answer cut at the token ceiling is still the seat's answer.

    That was the behaviour before 2026-11-23; dropping the seat for it turned runs that
    had succeeded into failures. The run now says the answer was cut instead.
    """
    orchestrator = _orchestrator(["cutting"])
    cut = Scripted(GenerateResponse(text="half an answer", finish_reason="length"))

    response = await orchestrator._call_provider(
        "cutting", cut, GenerateRequest(prompt="hi"), phase="critique"
    )

    assert response.text == "half an answer"
    warnings = orchestrator._execution_plan.get("warnings", [])
    assert any("cutting" in w and "token ceiling" in w for w in warnings), warnings


@pytest.mark.asyncio
async def test_a_refused_cut_answer_still_counts_its_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused answer was still billed: its tokens, its call and its model stay on record."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    seat = create_openrouter_for_model(SEAT)
    orchestrator = _orchestrator([SEAT])
    raw: dict[str, Any] = {
        "model": SEAT,
        "choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 5889, "completion_tokens": 24000, "total_tokens": 29889},
    }

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=raw)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with (
            patch.object(seat, "_get_client", new_callable=AsyncMock, return_value=client),
            pytest.raises(RuntimeError, match="empty_response"),
        ):
            await orchestrator._call_provider(
                SEAT,
                seat,
                GenerateRequest(prompt="hi", max_tokens=24000),
                phase="draft",
                remaining_providers=0,
            )

    assert orchestrator._cost_calls == {SEAT: 1}
    assert orchestrator._input_tokens == {SEAT: 5889}
    assert orchestrator._output_tokens == {SEAT: 24000}
    attempts = orchestrator._execution_plan["provider_attempts"]
    assert attempts[0]["adapter_reported_model"] == SEAT


def _prepared(mode: str) -> Orchestrator:
    with patch.object(Orchestrator, "_initialize_providers", lambda self: None):
        orchestrator = Orchestrator(
            list(FIVE),
            OrchestratorConfig(mode=mode, enable_artifacts=False, enable_health_check=False),
        )
        orchestrator._prepare_run("critic")
    return orchestrator


def test_security_preferences_keep_the_cli_seats_and_name_the_dropped_ones() -> None:
    """critic security prefers anthropic and openai: the claude and codex seats are those."""
    orchestrator = _prepared("security")

    assert orchestrator._provider_names == ["claude", "codex"]
    warnings = (orchestrator._execution_plan or {}).get("warnings", [])
    assert any(
        all(name in w for name in ("google/gemini-4-carbon", "opencode-kimi", "opencode-qwen"))
        for w in warnings
    ), warnings


def test_review_mode_keeps_every_seat_without_a_warning() -> None:
    orchestrator = _prepared("review")

    assert orchestrator._provider_names == FIVE
    assert not (orchestrator._execution_plan or {}).get("warnings")


@pytest.mark.asyncio
async def test_a_structured_request_failing_over_to_a_plain_hop_carries_its_schema() -> None:
    """A hop without structured output gets the schema in its prompt instead of a format
    it cannot enforce, or its model would never see the schema."""
    orchestrator = _orchestrator(["codex"], {"codex": "opencode-kimi"})
    hop = Scripted(GenerateResponse(text='{"verdict_field": "ok"}'))
    schema = StructuredOutputConfig(
        json_schema={
            "type": "object",
            "properties": {"verdict_field": {"type": "string"}},
            "required": ["verdict_field"],
        },
        name="test_schema",
    )
    request = GenerateRequest(
        messages=[
            Message(role="system", content="You are the synthesizer."),
            Message(
                role="user",
                content="Schema is enforced separately by structured output.\n\nTask: x",
            ),
        ],
        structured_output=schema,
    )
    dead = MagicMock()
    dead.generate = AsyncMock(side_effect=RuntimeError("invalid api key"))

    with (
        patch("asyncio.sleep", new_callable=AsyncMock),
        patch.object(
            orchestrator, "_instantiate_providers", return_value=({"opencode-kimi": hop}, {})
        ),
    ):
        await orchestrator._call_provider(
            "codex", dead, request, phase="synthesis", remaining_providers=0
        )

    sent = hop.requests[0]
    assert sent.structured_output is None
    assert sent.messages is not None
    assert "verdict_field" in str(sent.messages[-1].content)


def test_the_council_facade_rejects_models_it_cannot_pair() -> None:
    with pytest.raises(ValueError, match="Got 2 models for 3 providers"):
        Council(providers=list(THREE), config=CouncilConfig(models=["a", "b"]))


def test_an_eval_variant_that_breaks_the_model_pairing_is_rejected() -> None:
    base = CouncilConfig(providers=["claude", "codex"], models=["a", "b"])

    with pytest.raises(ValueError, match="Got 2 models for 3 providers"):
        _merge_variant_config(base, EvalVariant(name="three", providers=list(THREE)))


def test_a_dry_run_rejects_models_it_cannot_pair(isolated_home) -> None:
    result = CliRunner().invoke(
        app,
        ["run", "critic", "t", "--providers", ",".join(THREE), "--models", "a,b", "--dry-run"],
    )

    assert result.exit_code != 0
    assert "Got 2 models for 3 providers" in result.output + str(result.exception)


def test_eval_compare_pairs_models_after_each_variant_applies(isolated_home, tmp_path) -> None:
    """Five default seats and three models are fine when every variant runs on openrouter."""
    config_file = isolated_home / ".config" / "llm-council" / "config.yaml"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump({"defaults": {"providers": FIVE}}), encoding="utf-8")
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(
        yaml.safe_dump({"name": "d", "cases": [{"id": "c", "task": "t", "subagent": "critic"}]}),
        encoding="utf-8",
    )
    variants = tmp_path / "variants.yaml"
    variants.write_text(
        yaml.safe_dump({"name": "v", "variants": [{"name": "or", "providers": ["openrouter"]}]}),
        encoding="utf-8",
    )

    async def comparison_reached(*args: object, **kwargs: object) -> None:
        raise RuntimeError("comparison reached")

    with patch("llm_council.cli.main.run_eval_comparison", comparison_reached):
        result = CliRunner().invoke(
            app, ["eval-compare", str(dataset), str(variants), "--models", "a/x,b/y,c/z"]
        )

    assert "comparison reached" in result.output
    assert "Got 3 models" not in result.output


@pytest.mark.asyncio
async def test_eval_compare_rejects_a_bad_variant_before_running_any() -> None:
    base = CouncilConfig(providers=list(FIVE)).model_copy(update={"models": ["a/x", "b/y", "c/z"]})
    variants = EvalVariantsFile(
        name="v",
        variants=[EvalVariant(name="or", providers=["openrouter"]), EvalVariant(name="bad")],
    )
    dataset = EvalDataset(name="d", cases=[EvalCase(id="c", task="t", subagent="critic")])
    ran: list[object] = []

    async def record(*args: object, **kwargs: object) -> None:
        ran.append(kwargs.get("base_config"))

    with (
        patch("llm_council.evaluation.run_eval_dataset", record),
        pytest.raises(ValueError, match="Got 3 models for 5 providers"),
    ):
        await run_eval_comparison(dataset, variants, base_config=base)

    assert ran == []
