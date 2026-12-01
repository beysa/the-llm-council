"""Per-seat reasoning controls and explicit length-cut failures for slash-id seats.

2026-11-23: the default third seat ``google/gemini-4-carbon`` spent 23,997 of
24,000 completion tokens on hidden reasoning in a heavy-schema draft
(``drafter --mode arch``), returned no answer and was still billed. The
adapter sent no reasoning control on structured requests, and config.yaml
had no way to give one seat its own. With a reasoning object it still hit the
ceiling, and its cut-off free-text draft was critiqued as if it were finished.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from llm_council.engine.orchestrator import Orchestrator, OrchestratorConfig
from llm_council.providers.base import (
    ErrorType,
    GenerateRequest,
    ReasoningConfig,
    StructuredOutputConfig,
    classify_error,
)
from llm_council.providers.ollama import OllamaKimiProvider
from llm_council.providers.openrouter import OpenRouterProvider, create_openrouter_for_model

SEAT = "google/gemini-4-carbon"
SCHEMA = StructuredOutputConfig(
    json_schema={
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
        "additionalProperties": False,
    },
    name="test_schema",
    strict=True,
)


def _structured(**kwargs: Any) -> GenerateRequest:
    return GenerateRequest(
        prompt="Synthetic test", structured_output=SCHEMA, max_tokens=24000, **kwargs
    )


def _seat_from_config(
    reasoning: dict[str, Any], reasoning_off: dict[str, Any] | None = None
) -> OpenRouterProvider:
    """Build the seat the way a council run does: config entry -> orchestrator -> adapter."""
    entry: dict[str, Any] = {"reasoning": reasoning}
    if reasoning_off is not None:
        entry["reasoning_off"] = reasoning_off
    runner = Orchestrator(
        [SEAT],
        OrchestratorConfig(
            provider_configs={SEAT: entry},
            enable_artifacts=False,
            enable_health_check=False,
        ),
    )
    providers, errors = runner._instantiate_providers([SEAT])
    assert errors == {}
    seat = providers[SEAT]
    assert isinstance(seat, OpenRouterProvider)
    return seat


def test_config_loader_forwards_reasoning_only_for_slash_seats() -> None:
    from llm_council.cli.main import _load_provider_configs

    config = {
        "providers": [
            {
                "name": SEAT,
                "reasoning": {"max_tokens": 8000},
                "reasoning_off": {"effort": "low"},
            },
            # A native adapter takes no reasoning kwarg; forwarding one would take it down.
            {
                "name": "claude",
                "default_model": "claude-fable-5-1",
                "reasoning": {"effort": "low"},
                "reasoning_off": {"effort": "low"},
            },
            # Not a mapping: ignored, like other malformed entries.
            {"name": "perplexity/sonar-pro", "reasoning": "high", "reasoning_off": "low"},
        ]
    }
    with patch("llm_council.cli.main._load_config", return_value=config):
        assert _load_provider_configs() == {
            SEAT: {"reasoning": {"max_tokens": 8000}, "reasoning_off": {"effort": "low"}},
            "claude": {"default_model": "claude-fable-5-1"},
        }


def test_configured_seat_sends_its_reasoning_on_structured_requests() -> None:
    seat = _seat_from_config({"max_tokens": 8000})

    body = seat._build_request_body(
        _structured(reasoning=ReasoningConfig(enabled=True, effort="high"))
    )

    assert body.get("reasoning") == {"max_tokens": 8000}
    assert "reasoning_effort" not in body
    assert body["max_tokens"] == 24000
    assert body["response_format"]["type"] == "json_schema"


def test_configured_seat_reasoning_replaces_reasoning_effort_on_plain_requests() -> None:
    seat = _seat_from_config({"effort": "low"})

    body = seat._build_request_body(
        GenerateRequest(
            prompt="Synthetic test", reasoning=ReasoningConfig(enabled=True, effort="high")
        )
    )

    assert body.get("reasoning") == {"effort": "low"}
    assert "reasoning_effort" not in body


def test_unconfigured_seat_and_plain_provider_send_no_reasoning() -> None:
    for provider in (create_openrouter_for_model(SEAT), OpenRouterProvider(api_key="offline-test")):
        body = provider._build_request_body(_structured())
        assert "reasoning" not in body
        assert "reasoning_effort" not in body


def test_ollama_seat_sends_no_reasoning() -> None:
    body = OllamaKimiProvider(api_key="offline-test")._build_request_body(
        GenerateRequest(prompt="Synthetic test")
    )
    assert "reasoning" not in body


def _plain() -> GenerateRequest:
    return GenerateRequest(prompt="Synthetic test", max_tokens=24000)


def _finished(content: str | None, finish_reason: str = "length") -> dict[str, Any]:
    return {
        "id": "gen-synthetic",
        "model": SEAT,
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
                "native_finish_reason": "MAX_TOKENS" if finish_reason == "length" else "STOP",
            }
        ],
        "usage": {
            "prompt_tokens": 5889,
            "completion_tokens": 24000,
            "total_tokens": 29889,
            "completion_tokens_details": {"reasoning_tokens": 23997},
        },
    }


async def _generate(provider: OpenRouterProvider, request: GenerateRequest, raw: dict[str, Any]):
    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=raw)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with patch.object(provider, "_get_client", new_callable=AsyncMock, return_value=client):
            return await provider.generate(request)


REQUESTS = pytest.mark.parametrize(
    "make_request", [_structured, _plain], ids=["structured", "plain"]
)


CUT_OFF = [
    '{"result": "cut mid-obj',
    # A complete inner object does not make the cut-off outer one usable.
    '{"result": {"a": 1}, "more": "cut',
    '```json\n{"result": "cut',
    # A complete object followed by more text was still being written.
    '{"result": "ok"} and a closing sentence cut mid-wo',
    # A Markdown draft cut mid-sentence, the shape Carbon returned in council 9e42e7ac.
    "# Design\n\nThe seat should send",
    # An early, complete JSON example does not make the cut-off draft usable.
    '# Design\n```json\n{"a": 1}\n```\nThen the seat sho',
    # Deep nesting makes json.loads raise RecursionError instead of ValueError.
    pytest.param('{"result": ' + "[" * 5000, id="deep-nesting"),
]


def _assert_refused(caught: pytest.ExceptionInfo[RuntimeError]) -> None:
    message = str(caught.value)
    # empty_response is non-retryable: a retry would pay for the same cut-off answer again.
    assert classify_error(message) is ErrorType.EMPTY_RESPONSE
    assert SEAT in message
    assert "finish_reason=length" in message
    assert "23997 of 24000" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("content", CUT_OFF)
async def test_seat_leaves_a_cut_structured_answer_to_the_run(monkeypatch, content) -> None:
    """The seat refuses only an empty cut answer. The run reads any other the way its
    synthesis validator does, so the seat cannot refuse an object the validator would
    use (GPT-6-Astra review, 2026-12-01)."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    seat = create_openrouter_for_model(SEAT)

    response = await _generate(seat, _structured(), _finished(content))

    assert response.text == content
    assert response.finish_reason == "length"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "used"),
    [
        ('{"result": "ok"}\nNotes: the drafts disagreed on the cache lay', True),
        ('{"result": "cut mid-obj', False),
    ],
    ids=["object-then-cut-note", "cut-mid-object"],
)
async def test_a_structured_synthesis_cut_is_read_as_the_validator_reads_it(
    monkeypatch, content: str, used: bool
) -> None:
    """A cut structured synthesis answer that still holds an object is used; one that
    does not fails over as empty_response. Neither is recorded as a kept cut answer."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    runner = Orchestrator(
        [SEAT],
        OrchestratorConfig(
            enable_artifacts=False, enable_health_check=False, enable_graceful_degradation=True
        ),
    )
    seat = create_openrouter_for_model(SEAT)
    runner._execution_plan = {}

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_finished(content))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with patch.object(seat, "_get_client", new_callable=AsyncMock, return_value=client):
            if used:
                response = await runner._call_provider(
                    SEAT, seat, _structured(), phase="synthesis", remaining_providers=0
                )
                assert response.text == content
            else:
                with pytest.raises(RuntimeError, match="empty_response"):
                    await runner._call_provider(
                        SEAT, seat, _structured(), phase="synthesis", remaining_providers=0
                    )

    assert "cut_answers" not in runner._execution_plan


@pytest.mark.asyncio
async def test_the_refusal_names_the_finish_reason_it_got(monkeypatch) -> None:
    """A gateway behind OPENROUTER_BASE_URL may pass a provider's own spelling through."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    seat = create_openrouter_for_model(SEAT)

    with pytest.raises(RuntimeError) as caught:
        await _generate(seat, _plain(), _finished(None, "max_tokens"))

    assert "finish_reason=max_tokens" in str(caught.value)


@pytest.mark.asyncio
@REQUESTS
@pytest.mark.parametrize("content", [None, "", "  \n"])
async def test_seat_rejects_an_empty_answer_cut_at_the_ceiling(
    monkeypatch, make_request, content
) -> None:
    """Carbon's 2026-11-23 failure: all tokens went to reasoning and nothing was answered."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    seat = create_openrouter_for_model(SEAT)

    with pytest.raises(RuntimeError) as caught:
        await _generate(seat, make_request(), _finished(content))

    _assert_refused(caught)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["# Design\n\nThe seat should send", '{"result": "cut mid'])
async def test_seat_returns_a_free_text_answer_cut_at_the_ceiling(monkeypatch, content) -> None:
    """A cut prose answer still reaches the run, as it did before 2026-11-23: refusing it
    dropped critique seats and failed whole runs. The orchestrator warns about the cut."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    seat = create_openrouter_for_model(SEAT)

    response = await _generate(seat, _plain(), _finished(content))

    assert response.text == content
    assert response.finish_reason == "length"


NO_REASONING = pytest.mark.parametrize(
    "requested",
    [ReasoningConfig(enabled=False), ReasoningConfig(enabled=True, effort="none")],
    ids=["profile-off", "effort-none"],
)


@NO_REASONING
@pytest.mark.parametrize(
    "configured", [{"effort": "medium"}, {"max_tokens": 8000}], ids=["effort", "max-tokens"]
)
def test_off_drops_a_seat_reasoning_that_names_no_off_object(
    requested: ReasoningConfig, configured: dict[str, Any]
) -> None:
    """A model that thinks only when asked (Claude over OpenRouter) is off when no object
    is sent; a fixed floor turned its thinking on (third pre-push review, 2026-12-01)."""
    seat = _seat_from_config(configured)

    for request in (
        GenerateRequest(prompt="Synthetic test", reasoning=requested),
        _structured(reasoning=requested),
    ):
        body = seat._build_request_body(request)
        assert "reasoning" not in body
        assert "reasoning_effort" not in body


@NO_REASONING
def test_off_sends_the_seat_reasoning_off_object(requested: ReasoningConfig) -> None:
    """A model that thinks by default (Gemini Carbon) thinks at its own depth without an
    object, the 2026-11-23 trap, so its config entry names what off sends."""
    seat = _seat_from_config({"effort": "medium"}, reasoning_off={"effort": "minimal"})

    for request in (
        GenerateRequest(prompt="Synthetic test", reasoning=requested),
        _structured(reasoning=requested),
    ):
        body = seat._build_request_body(request)
        assert body.get("reasoning") == {"effort": "minimal"}
        assert "reasoning_effort" not in body


def test_a_lower_requested_effort_lowers_the_seat_reasoning() -> None:
    """--reasoning-profile light asks for low; the seat's medium must not raise it."""
    seat = _seat_from_config({"effort": "medium"})

    body = seat._build_request_body(
        GenerateRequest(
            prompt="Synthetic test", reasoning=ReasoningConfig(enabled=True, effort="low")
        )
    )

    assert body["reasoning"] == {"effort": "low"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "entry", "sent", "action"),
    [
        (
            ReasoningConfig(enabled=True, effort="low"),
            {"reasoning": {"effort": "medium"}},
            {"effort": "low"},
            "transformed",
        ),
        (
            ReasoningConfig(enabled=False),
            {"reasoning": {"effort": "medium"}, "reasoning_off": {"effort": "low"}},
            {"effort": "low"},
            "transformed",
        ),
        (ReasoningConfig(enabled=False), {"reasoning": {"effort": "medium"}}, None, "dropped"),
    ],
    ids=["light", "off-with-off-object", "off-without"],
)
async def test_a_structured_request_sends_and_records_the_seat_reasoning(
    monkeypatch,
    requested: ReasoningConfig,
    entry: dict[str, Any],
    sent: dict[str, Any] | None,
    action: str,
) -> None:
    """The compiled request keeps the run's reasoning for the seat, and the run records
    what the seat really sent, or that it sent nothing."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    runner = Orchestrator(
        [SEAT],
        OrchestratorConfig(
            provider_configs={SEAT: entry},
            enable_artifacts=False,
            enable_health_check=False,
        ),
    )
    providers, _ = runner._instantiate_providers([SEAT])
    seat = providers[SEAT]
    runner._execution_plan = {}
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_finished('{"result": "ok"}', "stop"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with patch.object(seat, "_get_client", new_callable=AsyncMock, return_value=client):
            await runner._call_provider(
                SEAT,
                seat,
                _structured(reasoning=requested),
                phase="synthesis",
            )

    assert bodies[0].get("reasoning") == sent
    compiled = runner._execution_plan["phase_request_compilation"]["synthesis"][0]
    reasoning = [d for d in compiled["decisions"] if d["option"] == "reasoning"]
    assert [d["action"] for d in reasoning] == [action], reasoning
    if sent is not None:
        assert '"low"' in reasoning[0]["detail"]


@pytest.mark.asyncio
@REQUESTS
@pytest.mark.parametrize(
    "content",
    ['{"result": "ok"}', '```json\n{"result": "ok"}\n```', '```json\n{"result": "ok"}'],
)
async def test_seat_keeps_one_complete_json_object_that_hit_the_ceiling(
    monkeypatch, make_request, content
) -> None:
    """Reaching the ceiling right after the object closes leaves it to the validator."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    seat = create_openrouter_for_model(SEAT)

    response = await _generate(seat, make_request(), _finished(content))

    assert response.finish_reason == "length"
    assert response.text == content


@pytest.mark.asyncio
@REQUESTS
@pytest.mark.parametrize("content", ["# Design\n\nA finished prose draft.", '{"result": "ok"}'])
async def test_seat_keeps_an_answer_that_finished_normally(
    monkeypatch, make_request, content
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    seat = create_openrouter_for_model(SEAT)

    response = await _generate(seat, make_request(), _finished(content, "stop"))

    assert response.finish_reason == "stop"
    assert response.text == content
