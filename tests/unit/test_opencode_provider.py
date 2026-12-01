"""OpenCode Go adapter: endpoint, headers, effort mapping, and how its failures classify.

The classification tests matter most. The degradation policy reads error text: an auth
or billing failure fails over at once, a rate limit is retried, and an unclassified
error earns one retry and then drops the seat without trying its failover.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from llm_council.engine.orchestrator import Orchestrator
from llm_council.providers.base import (
    ErrorType,
    GenerateRequest,
    Message,
    ReasoningConfig,
    StructuredOutputConfig,
    classify_error,
)
from llm_council.providers.compiler import compile_request_for_provider
from llm_council.providers.opencode import (
    OpenCodeGoProvider,
    OpenCodeKimiProvider,
    OpenCodeQwenProvider,
)
from llm_council.providers.registry import get_registry

CHAT_URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
USAGE_URL = "https://opencode.ai/inference/go/v1/usage"
RESETS = "2026-12-07T00:00:00.000Z"
SCHEMA = StructuredOutputConfig(json_schema={"type": "object"}, name="test_schema")
SEATS = [
    (OpenCodeGoProvider, "opencode", "kimi-k3.1-pro"),
    (OpenCodeKimiProvider, "opencode-kimi", "kimi-k3.1-pro"),
    (OpenCodeQwenProvider, "opencode-qwen", "qwen4-max"),
]

Handler = Callable[[httpx.Request], httpx.Response]


def _request(**kwargs: object) -> GenerateRequest:
    return GenerateRequest(messages=[Message(role="user", content="hi")], **kwargs)


def _provider(handler: Handler) -> OpenCodeGoProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenCodeKimiProvider(api_key="sk-test", http_client=client)


def _answer(text: str, finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "kimi-k3.1-pro",
            "choices": [
                {
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
    )


def _usage(**statuses: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "usage": {
                meter: {
                    "status": status,
                    "percent": 100 if status == "rate-limited" else 10,
                    "resetsAt": RESETS,
                }
                for meter, status in statuses.items()
            }
        },
    )


async def _failure(handler: Handler) -> Exception:
    with pytest.raises(Exception) as excinfo:
        await _provider(handler).generate(_request())
    return excinfo.value


def _policy_text(error: BaseException) -> str:
    """The text the degradation policy classifies: the orchestrator's own rendering."""
    return Orchestrator._format_exception_chain(object.__new__(Orchestrator), error)


@pytest.mark.parametrize(("adapter", "provider_name", "model"), SEATS)
def test_seats_are_registered_with_pinned_models(
    adapter: type[OpenCodeGoProvider], provider_name: str, model: str
) -> None:
    assert adapter.name == provider_name
    assert model == adapter.DEFAULT_MODEL
    assert type(get_registry().get_provider(provider_name)) is adapter


def test_every_seat_has_an_entry_point() -> None:
    """`council run` finds providers only through entry points; a missing one is invisible."""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    for adapter, provider_name, _model in SEATS:
        assert f'{provider_name} = "llm_council.providers.opencode:{adapter.__name__}"' in text


def test_structured_output_and_tools_are_off() -> None:
    """Same guard as the Ollama seats: prompt-based JSON keeps heavy schemas from dropping it."""
    assert OpenCodeGoProvider.capabilities.structured_output is False
    assert OpenCodeGoProvider.capabilities.tool_use is False


@pytest.mark.asyncio
async def test_streaming_is_not_offered() -> None:
    """A stream would surface Go's errors and its finish reason past the adapter's checks."""
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _answer("never sent")

    assert OpenCodeGoProvider.capabilities.streaming is False
    with pytest.raises(ValueError, match="does not stream"):
        await _provider(handler).generate(_request(stream=True))
    assert calls == []


def test_defaults_target_opencode_go(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCODE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENCODE_MODEL", raising=False)

    provider = OpenCodeGoProvider(api_key="sk-test")

    assert provider._base_url == "https://opencode.ai/inference/go/openai/v1"
    assert provider._default_model == "kimi-k3.1-pro"
    assert provider._usage_url() == USAGE_URL


def test_opencode_model_moves_only_the_generic_seat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENCODE_MODEL", "glm-5.3")

    assert OpenCodeGoProvider(api_key="sk-test")._default_model == "glm-5.3"
    assert OpenCodeKimiProvider(api_key="sk-test")._default_model == "kimi-k3.1-pro"
    assert OpenCodeQwenProvider(api_key="sk-test")._default_model == "qwen4-max"


def test_headers_name_the_client_and_keep_one_session_per_seat() -> None:
    """Go asks for the client's own user agent and a stable session id per conversation."""
    seat = OpenCodeKimiProvider(api_key="sk-test")
    headers = seat._get_headers()

    assert headers["Authorization"] == "Bearer sk-test"
    assert headers["User-Agent"].startswith("the-llm-council/")
    assert re.fullmatch(r"[0-9a-f]{32}", headers["x-opencode-session"])
    assert seat._get_headers()["x-opencode-session"] == headers["x-opencode-session"]
    other = OpenCodeKimiProvider(api_key="sk-test")._get_headers()
    assert other["x-opencode-session"] != headers["x-opencode-session"]
    assert "HTTP-Referer" not in headers
    assert "X-Title" not in headers


def test_a_missing_key_is_an_authentication_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)

    with pytest.raises(ValueError) as excinfo:
        OpenCodeKimiProvider()._get_headers()

    assert "OPENCODE_API_KEY" in str(excinfo.value)
    assert classify_error(_policy_text(excinfo.value)) == ErrorType.AUTH


@pytest.mark.parametrize(
    ("model", "requested", "sent"),
    [
        # Go accepted a raw medium on both seat models (2026-11-30 19:57): sent as asked,
        # not raised to high, which spent the shared allowance faster.
        ("kimi-k3.1-pro", "medium", "medium"),
        # none was never sent to Go: the shallowest listed level stands in for it.
        ("kimi-k3.1-pro", "none", "low"),
        ("kimi-k3.1-pro", "low", "low"),
        ("kimi-k3.1-pro", "high", "high"),
        ("qwen4-max", "medium", "medium"),
        ("qwen4-max", "none", "low"),
        ("kimi-k3", "medium", "max"),
        ("glm-5.3", "medium", "medium"),
    ],
)
def test_effort_is_mapped_to_one_the_model_accepts(model: str, requested: str, sent: str) -> None:
    request = _request(model=model, reasoning=ReasoningConfig(enabled=True, effort=requested))

    body = OpenCodeGoProvider(api_key="sk-test")._build_request_body(request)

    assert body["reasoning_effort"] == sent


@pytest.mark.parametrize(
    ("model", "sent"), [("kimi-k3.1-pro", "low"), ("qwen4-max", "low"), ("glm-5.3", "none")]
)
def test_off_asks_go_for_the_shallowest_effort_the_model_takes(model: str, sent: str) -> None:
    """Without an effort the model thinks at its own default depth: on kimi-k3.1-pro that
    was deeper than high (2026-11-30 probe: 227 reasoning characters against 156)."""
    request = _request(model=model, reasoning=ReasoningConfig(enabled=False))

    body = OpenCodeGoProvider(api_key="sk-test")._build_request_body(request)

    assert body.get("reasoning_effort") == sent


def test_the_compile_record_says_what_off_sends_to_go() -> None:
    compiled = compile_request_for_provider(
        "opencode-kimi", _request(reasoning=ReasoningConfig(enabled=False))
    )

    reasoning = [d for d in compiled.decisions if d.option == "reasoning"]
    assert [d.action for d in reasoning] == ["transformed"], reasoning
    assert "shallowest" in reasoning[0].detail


@pytest.mark.asyncio
async def test_a_request_reaches_go_chat_completions() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _answer("hello back")

    response = await _provider(handler).generate(_request(max_tokens=100))

    assert response.text == "hello back"
    assert str(seen[0].url) == CHAT_URL
    body = json.loads(seen[0].content)
    assert body["model"] == "kimi-k3.1-pro"
    assert body["max_tokens"] == 100
    assert seen[0].headers["x-opencode-session"]


@pytest.mark.asyncio
async def test_a_key_without_go_fails_over_as_billing() -> None:
    error = await _failure(
        lambda request: httpx.Response(
            403,
            json={
                "type": "error",
                "error": {
                    "type": "EntitlementError",
                    "message": "OpenCode Go subscription required.",
                },
            },
        )
    )

    assert "subscription required" in str(error)
    assert classify_error(_policy_text(error)) == ErrorType.BILLING


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "forbidden",
    [
        httpx.Response(
            403, json={"type": "error", "error": {"type": "PolicyError", "message": "Region"}}
        ),
        httpx.Response(403, text="Forbidden"),
    ],
)
async def test_other_403s_keep_their_own_wording(forbidden: httpx.Response) -> None:
    """Only Go's EntitlementError says the key has no Go; a 403 alone does not."""
    error = await _failure(lambda request: forbidden)

    assert isinstance(error, httpx.HTTPStatusError)
    assert "payment required" not in _policy_text(error)
    assert classify_error(_policy_text(error)) != ErrorType.BILLING


@pytest.mark.asyncio
async def test_a_spent_allowance_fails_over_at_once_as_billing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == USAGE_URL:
            assert request.headers["Authorization"] == "Bearer sk-test"
            return _usage(rolling="ok", weekly="rate-limited", monthly="ok")
        return httpx.Response(429, json={"type": "error", "error": {"message": "limited"}})

    error = await _failure(handler)

    assert f"weekly limit (resets {RESETS})" in str(error)
    assert classify_error(_policy_text(error)) == ErrorType.BILLING


@pytest.mark.asyncio
@pytest.mark.parametrize("usage_status", [200, 500])
async def test_any_other_429_stays_a_retryable_rate_limit(usage_status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == USAGE_URL:
            if usage_status == 200:
                return _usage(rolling="ok", weekly="ok", monthly="ok")
            return httpx.Response(usage_status)
        return httpx.Response(429, text="Too Many Requests")

    error = await _failure(handler)

    assert isinstance(error, httpx.HTTPStatusError)
    assert classify_error(_policy_text(error)) == ErrorType.RATE_LIMIT


@pytest.mark.asyncio
async def test_a_rejected_key_fails_over_as_auth() -> None:
    error = await _failure(lambda request: httpx.Response(401, json={"error": "invalid key"}))

    assert classify_error(_policy_text(error)) == ErrorType.AUTH


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{}, {"structured_output": SCHEMA}], ids=["plain", "structured"])
async def test_an_empty_answer_cut_at_the_ceiling_is_an_empty_response(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(Exception) as excinfo:
        await _provider(lambda request: _answer("", finish_reason="length")).generate(
            _request(**kwargs)
        )
    error = excinfo.value

    assert str(error).startswith("empty_response:")
    assert "--max-tokens" in str(error)
    assert classify_error(_policy_text(error)) == ErrorType.EMPTY_RESPONSE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "kwargs"),
    [("half an ans", {}), ('{"half": "an ans', {"structured_output": SCHEMA})],
    ids=["prose", "structured"],
)
async def test_a_cut_answer_reaches_the_run(text: str, kwargs: dict[str, object]) -> None:
    """The adapter refuses only an empty cut answer. The run decides about any other: it
    keeps cut prose and degrades the run, and fails a synthesis answer over when its
    validator cannot read an object out of it."""
    response = await _provider(lambda request: _answer(text, finish_reason="length")).generate(
        _request(**kwargs)
    )

    assert response.text == text
    assert response.finish_reason == "length"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    [
        httpx.Response(
            404,
            json={"error": {"type": "NotFoundError", "message": "Model kimi-k3.1-pro not found"}},
        ),
        httpx.Response(
            400,
            json={"error": {"type": "MissingSessionID", "message": "x-opencode-session required"}},
        ),
        httpx.Response(
            403, json={"type": "error", "error": {"type": "PolicyError", "message": "Region"}}
        ),
        httpx.Response(403, text="Forbidden"),
    ],
    ids=["404-model", "400-session", "403-policy", "403-bare"],
)
async def test_a_refused_model_or_request_fails_over_at_once(refusal: httpx.Response) -> None:
    """Go cannot serve the seat: its next hop should, without a retry first."""
    error = await _failure(lambda request: refusal)

    assert classify_error(_policy_text(error)) == ErrorType.MODEL_UNAVAILABLE


@pytest.mark.asyncio
async def test_a_complete_json_object_at_the_ceiling_is_kept() -> None:
    response = await _provider(
        lambda request: _answer('{"ok": true}', finish_reason="length")
    ).generate(_request())

    assert response.text == '{"ok": true}'


@pytest.mark.asyncio
async def test_doctor_without_a_key_needs_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)

    result = await OpenCodeGoProvider().doctor()

    assert result.ok is False
    assert result.details["error"] == "missing_api_key"


@pytest.mark.asyncio
async def test_doctor_reports_the_meters() -> None:
    healthy = await _provider(lambda request: _usage(rolling="ok", weekly="ok")).doctor()
    spent = await _provider(lambda request: _usage(rolling="rate-limited", weekly="ok")).doctor()
    rejected = await _provider(lambda request: httpx.Response(401)).doctor()

    assert healthy.ok is True
    assert healthy.details["usage"]["weekly"]["status"] == "ok"
    assert spent.ok is False
    assert "5-hour limit" in spent.message
    assert rejected.ok is False
    assert rejected.details["status_code"] == 401
