"""Fixes from the pre-push reviews of 2026-11-30.

Cut answers, the accounting of refused answers, security-mode seat preferences,
structured failovers and model-count checks. The later reviews and the owner's
cut-answer rule (2026-12-01) add: a synthesis answer the ceiling cut before any JSON
object closed fails over from every adapter, one whose object closed is used, a kept
cut answer marks the run degraded under its seat, and --models pair with seats by name.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from llm_council.cli.main import app
from llm_council.council import Council
from llm_council.engine.orchestrator import CouncilResult, Orchestrator, OrchestratorConfig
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
from llm_council.providers.opencode import OpenCodeKimiProvider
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


class Sequenced(Scripted):
    """Answers with each response in turn, then keeps answering with the last one."""

    def __init__(self, *responses: GenerateResponse) -> None:
        super().__init__(responses[-1])
        self.responses = list(responses)

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        return self.responses[min(len(self.requests), len(self.responses)) - 1]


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
async def test_a_kept_cut_answer_marks_the_run_degraded() -> None:
    """The owner's rule (2026-12-01): a cut answer is kept, and the run says so in its
    status and its degradation report, not only in a warning line."""
    orchestrator = _orchestrator(["cutting"])
    cut = Scripted(GenerateResponse(text="half an answer", finish_reason="length"))

    await orchestrator._call_provider(
        "cutting", cut, GenerateRequest(prompt="hi"), phase="critique"
    )

    plan = {
        "required_phases": ["draft", "critique", "synthesis"],
        "selected_providers": ["cutting"],
        **(orchestrator._execution_plan or {}),
    }
    finished: dict[str, Any] = {"drafts": {"cutting": "a draft"}, "critique": "a critique"}
    result = CouncilResult(success=True, execution_plan=plan, **finished)
    control = CouncilResult(
        success=True,
        execution_plan={key: value for key, value in plan.items() if key != "cut_answers"},
        **finished,
    )

    assert result.success is True
    assert result.execution_status == "degraded"
    assert (result.degradation_report or {}).get("cut_answers") == [
        {"provider": "cutting", "phase": "critique", "finish_reason": "length"}
    ]
    assert control.execution_status == "completed"


@pytest.mark.asyncio
async def test_a_complete_json_object_at_the_ceiling_is_not_called_cut() -> None:
    """Reaching the ceiling just as the object closes leaves a whole answer."""
    orchestrator = _orchestrator(["exact"])
    exact = Scripted(GenerateResponse(text='{"verdict_field": "ok"}', finish_reason="length"))

    await orchestrator._call_provider(
        "exact", exact, GenerateRequest(prompt="hi"), phase="synthesis"
    )

    plan = orchestrator._execution_plan or {}
    assert "cut_answers" not in plan
    assert not any("token ceiling" in w for w in plan.get("warnings", [])), plan


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "finish_reason", ["length", "max_tokens", "MAX_TOKENS", "FinishReason.MAX_TOKENS"]
)
async def test_every_provider_spelling_of_a_token_cut_counts(finish_reason: str) -> None:
    """OpenAI-style APIs say length, Anthropic and Vertex max_tokens, Gemini MAX_TOKENS."""
    orchestrator = _orchestrator(["cutting"])
    cut = Scripted(GenerateResponse(text="half an answer", finish_reason=finish_reason))

    await orchestrator._call_provider("cutting", cut, GenerateRequest(prompt="hi"), phase="draft")

    plan = orchestrator._execution_plan or {}
    assert [entry["provider"] for entry in plan.get("cut_answers", [])] == ["cutting"]
    assert any("cutting" in w and "token ceiling" in w for w in plan.get("warnings", [])), plan


def _go_answer(content: str, finish_reason: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "kimi-k3.1-pro",
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 24000, "total_tokens": 24003},
        },
    )


@pytest.mark.asyncio
async def test_a_prompt_json_answer_cut_at_the_ceiling_fails_over_at_once() -> None:
    """A hop without structured output gets the schema in its prompt, so it owes the object
    there too: a cut one goes on to the next hop instead of returning as the answer, which
    left synthesis retrying the same seat for a paid, cut answer each time."""
    orchestrator = _orchestrator(
        ["codex"], {"codex": "opencode-kimi", "opencode-kimi": "ollama-kimi"}
    )
    sent: list[httpx.Request] = []

    def go(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _go_answer('{"verdict_field": "cut mid-obj', "length")

    opencode = OpenCodeKimiProvider(
        api_key="sk-test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(go))
    )
    ollama = Scripted(GenerateResponse(text='{"verdict_field": "ok"}'))
    hops: dict[str, ProviderAdapter] = {"opencode-kimi": opencode, "ollama-kimi": ollama}
    dead = MagicMock()
    dead.generate = AsyncMock(side_effect=RuntimeError("invalid api key"))

    def instantiate(names: list[str], **_: object) -> tuple[dict[str, ProviderAdapter], dict]:
        return {name: hops[name] for name in names}, {}

    with (
        patch("asyncio.sleep", new_callable=AsyncMock),
        patch.object(orchestrator, "_instantiate_providers", side_effect=instantiate),
    ):
        response = await orchestrator._call_provider(
            "codex", dead, _synthesis_request(), phase="synthesis", remaining_providers=0
        )

    assert response.text == '{"verdict_field": "ok"}'
    assert len(sent) == 1
    assert "verdict_field" in json.loads(sent[0].content)["messages"][-1]["content"]


def _synthesizer(seat_name: str, seat: ProviderAdapter) -> Orchestrator:
    """A critic run whose only synthesis seat is ``seat`` (a name without a slash, so a
    COUNCIL_MODELS set in the shell cannot swap real OpenRouter seats in)."""
    with patch("llm_council.engine.orchestrator.get_registry") as registry:
        registry.return_value = MagicMock()
        registry.return_value.get_provider.return_value = seat
        orchestrator = Orchestrator(
            providers=[seat_name],
            config=OrchestratorConfig(enable_artifacts=False, enable_health_check=False),
        )
    orchestrator._task = "Say ok."
    orchestrator._subagent_name = "critic"
    orchestrator._prepare_run("critic")
    orchestrator._schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }
    return orchestrator


@pytest.mark.asyncio
async def test_a_synthesis_answer_cut_after_a_whole_object_is_used() -> None:
    """The synthesis validator reads the first whole object out of surrounding text, so an
    answer the ceiling cut after its object closed is usable. Refusing it aborted an
    OpenCode-only synthesis (third pre-push review, 2026-12-01)."""

    def go(request: httpx.Request) -> httpx.Response:
        return _go_answer('{"ok": true}\n\nNotes: the drafts disagreed on the cache lay', "length")

    seat = OpenCodeKimiProvider(
        api_key="sk-test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(go))
    )
    orchestrator = _synthesizer("opencode-kimi", seat)

    result, _attempts = await orchestrator._run_synthesis(
        {"opencode-kimi": "draft text"}, "critique text"
    )

    assert result.ok is True
    assert "cut_answers" not in (orchestrator._execution_plan or {})


@pytest.mark.asyncio
async def test_a_retried_synthesis_attempt_leaves_no_cut_record() -> None:
    """Only a kept answer degrades the run. A cut attempt whose object closed but failed
    the schema is retried; it must not stay in cut_answers once the retry is whole."""
    seat = Sequenced(
        GenerateResponse(text='{"wrong": 1}\n\nNotes: the drafts disag', finish_reason="length"),
        GenerateResponse(text='{"ok": true}', finish_reason="stop"),
    )
    orchestrator = _synthesizer("plain", seat)

    result, attempts = await orchestrator._run_synthesis({"plain": "draft text"}, "critique text")

    assert result.ok is True
    assert attempts == 2
    assert "cut_answers" not in (orchestrator._execution_plan or {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        '{"ok": tr',
        # Deep nesting makes json.loads raise RecursionError instead of ValueError.
        pytest.param('{"ok": ' + "[" * 5000, id="deep-nesting"),
        # An integer past Python's conversion limit makes it raise a plain ValueError.
        pytest.param('{"n": ' + "1" * 5000, id="oversized-integer"),
    ],
)
async def test_an_unusable_synthesis_cut_fails_over_from_a_plain_adapter(text: str) -> None:
    """A synthesis answer cut before any object closed is refused by the run itself, so it
    fails over from every adapter: plain openrouter, Sakana and the native adapters do not
    refuse it on their own, and synthesis used to retry the same seat for it."""
    orchestrator = _orchestrator(["plain"], {"plain": "hop"})
    plain = Scripted(GenerateResponse(text=text, finish_reason="length"))
    hop = Scripted(GenerateResponse(text='{"ok": true}'))

    with (
        patch("asyncio.sleep", new_callable=AsyncMock),
        patch.object(orchestrator, "_instantiate_providers", return_value=({"hop": hop}, {})),
    ):
        response = await orchestrator._call_provider(
            "plain",
            plain,
            GenerateRequest(prompt="Return the JSON."),
            phase="synthesis",
            remaining_providers=0,
        )

    assert response.text == '{"ok": true}'
    assert len(plain.requests) == 1
    assert "cut_answers" not in orchestrator._execution_plan


@pytest.mark.asyncio
async def test_a_cut_answer_from_a_failover_hop_is_recorded_under_its_seat() -> None:
    """The draft belongs to the seat. The hop that wrote it may be a seat of the run too,
    and that seat's own draft is whole (third pre-push review, 2026-12-01)."""
    orchestrator = _orchestrator(["opencode-kimi"], {"opencode-kimi": "moonshotai/kimi-k3.1-pro"})
    hop = Scripted(GenerateResponse(text="half a draft", finish_reason="length"))
    dead = MagicMock()
    dead.generate = AsyncMock(side_effect=RuntimeError("invalid api key"))

    with (
        patch("asyncio.sleep", new_callable=AsyncMock),
        patch.object(
            orchestrator,
            "_instantiate_providers",
            return_value=({"moonshotai/kimi-k3.1-pro": hop}, {}),
        ),
    ):
        await orchestrator._call_provider(
            "opencode-kimi",
            dead,
            GenerateRequest(prompt="hi"),
            phase="draft",
            remaining_providers=0,
        )

    warnings = orchestrator._execution_plan.get("warnings", [])
    assert any(
        w.startswith("opencode-kimi draft answer") and "served by moonshotai/kimi-k3.1-pro" in w
        for w in warnings
    ), warnings
    assert orchestrator._execution_plan["cut_answers"] == [
        {
            "provider": "opencode-kimi",
            "served_by": "moonshotai/kimi-k3.1-pro",
            "phase": "draft",
            "finish_reason": "length",
        }
    ]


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


def _prepared(
    mode: str, providers: list[str] | None = None, models: list[str] | None = None
) -> Orchestrator:
    with patch.object(Orchestrator, "_initialize_providers", lambda self: None):
        orchestrator = Orchestrator(
            list(providers or FIVE),
            OrchestratorConfig(
                mode=mode, models=models, enable_artifacts=False, enable_health_check=False
            ),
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


def test_security_preferences_pair_each_model_with_its_own_seat() -> None:
    """--models pair with --providers by name. The preference filter reorders the seats to
    [claude, codex]; pairing with that order sent each model to the other vendor."""
    orchestrator = _prepared("security", ["codex", "claude"], ["gpt-6-astra", "claude-fable-5-1"])

    assert orchestrator._provider_names == ["claude", "codex"]
    overrides = orchestrator._resolved_model_overrides
    assert overrides.get("codex") == "gpt-6-astra"
    assert overrides.get("claude") == "claude-fable-5-1"


def test_models_survive_a_preference_filter_that_drops_seats() -> None:
    """Three models for three seats still pair when the filter keeps two of the seats."""
    orchestrator = _prepared("security", ["claude", "codex", SEAT], ["m-claude", "m-codex", SEAT])

    assert orchestrator._provider_names == ["claude", "codex"]
    overrides = orchestrator._resolved_model_overrides
    assert overrides.get("claude") == "m-claude"
    assert overrides.get("codex") == "m-codex"


def _synthesis_request() -> GenerateRequest:
    schema = StructuredOutputConfig(
        json_schema={
            "type": "object",
            "properties": {"verdict_field": {"type": "string"}},
            "required": ["verdict_field"],
        },
        name="test_schema",
    )
    return GenerateRequest(
        messages=[
            Message(role="system", content="You are the synthesizer."),
            Message(
                role="user",
                content="Schema is enforced separately by structured output.\n\nTask: x",
            ),
        ],
        structured_output=schema,
    )


@pytest.mark.asyncio
async def test_a_structured_request_failing_over_to_a_plain_hop_carries_its_schema() -> None:
    """A hop without structured output gets the schema in its prompt instead of a format
    it cannot enforce, or its model would never see the schema."""
    orchestrator = _orchestrator(["codex"], {"codex": "opencode-kimi"})
    hop = Scripted(GenerateResponse(text='{"verdict_field": "ok"}'))
    request = _synthesis_request()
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
