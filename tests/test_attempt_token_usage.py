"""Each provider attempt records Council's input estimate beside the provider's own count.

The phase budget decides from a character-based estimate. These two fields let a
later run check that estimate against what the provider says it received, per
phase and per attempt, instead of only the run-wide total in ``cost_estimate``.
"""

import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_council.engine.degradation import DegradationPolicy
from llm_council.engine.orchestrator import (
    Orchestrator,
    OrchestratorConfig,
    _reported_usage,
    _request_text_parts,
)
from llm_council.providers.base import (
    GenerateRequest,
    GenerateResponse,
    Message,
    StructuredOutputConfig,
    UnusableResponseError,
)


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    @asynccontextmanager
    async def slot(*args, **kwargs):
        yield 0.0

    monkeypatch.setattr("llm_council.engine.orchestrator.provider_call_slot", slot)
    monkeypatch.setattr(DegradationPolicy, "BASE_RETRY_DELAY_MS", 0)
    monkeypatch.chdir(tmp_path)


def make_orchestrator():
    with patch("llm_council.engine.orchestrator.get_registry", return_value=MagicMock()):
        orch = Orchestrator(
            [],
            OrchestratorConfig(
                enable_artifacts=False,
                enable_health_check=False,
                enable_graceful_degradation=False,
            ),
        )
    orch._execution_plan = {}
    adapter = MagicMock()
    adapter.supports = AsyncMock(return_value=False)
    return orch, adapter


def request_of(text: str) -> GenerateRequest:
    return GenerateRequest(messages=[Message(role="user", content=text)])


@pytest.mark.asyncio
async def test_completed_attempt_records_estimate_and_reported_usage():
    orch, adapter = make_orchestrator()
    adapter.generate = AsyncMock(
        return_value=GenerateResponse(
            text="review",
            usage={"prompt_tokens": 1234, "completion_tokens": 56, "total_tokens": 1290},
        )
    )

    await orch._call_provider("codex", adapter, request_of("x" * 4000), phase="critique")

    attempt = orch._execution_plan["provider_attempts"][0]
    # codex budget: 4,000 chars / 4.0 * 1.15 padding
    assert attempt["estimated_input_tokens"] == 1150
    assert attempt["estimate_method"] == "chars_div_4_padded"
    assert attempt["reported_usage"] == {
        "prompt_tokens": 1234,
        "completion_tokens": 56,
        "total_tokens": 1290,
    }


@pytest.mark.asyncio
async def test_estimate_follows_the_delivered_text():
    orch, adapter = make_orchestrator()
    adapter.generate = AsyncMock(return_value=GenerateResponse(text="ok"))

    await orch._call_provider("codex", adapter, request_of("y" * 4000), phase="synthesis")
    await orch._call_provider("codex", adapter, request_of("y" * 8000), phase="synthesis")

    short, long = orch._execution_plan["provider_attempts"]
    assert long["estimated_input_tokens"] == 2 * short["estimated_input_tokens"]


@pytest.mark.asyncio
async def test_unreported_usage_is_explicit_none():
    orch, adapter = make_orchestrator()
    adapter.generate = AsyncMock(return_value=GenerateResponse(text="draft"))

    await orch._call_provider("codex", adapter, request_of("task"), phase="draft")

    attempt = orch._execution_plan["provider_attempts"][0]
    assert "reported_usage" in attempt
    assert attempt["reported_usage"] is None


@pytest.mark.asyncio
async def test_refused_but_billed_answer_keeps_its_reported_usage():
    orch, adapter = make_orchestrator()
    billed = GenerateResponse(text="", usage={"prompt_tokens": 900, "completion_tokens": 24000})
    adapter.generate = AsyncMock(side_effect=UnusableResponseError("cut", response=billed))

    with pytest.raises(UnusableResponseError):
        await orch._call_provider("codex", adapter, request_of("task"), phase="synthesis")

    attempt = orch._execution_plan["provider_attempts"][0]
    assert attempt["status"] == "failed"
    assert attempt["reported_usage"] == {"prompt_tokens": 900, "completion_tokens": 24000}


def test_estimate_text_follows_adapter_input_precedence():
    both = GenerateRequest(
        prompt="UNUSED_PROMPT", messages=[Message(role="user", content="used message")]
    )
    assert _request_text_parts(both) == ["used message"]
    assert _request_text_parts(GenerateRequest(prompt="only prompt")) == ["only prompt"]


def test_estimate_text_counts_a_native_structured_output_schema():
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
    request = GenerateRequest(
        messages=[Message(role="user", content="task")],
        structured_output=StructuredOutputConfig(json_schema=schema),
    )
    parts = _request_text_parts(request)
    assert parts[0] == "task"
    assert json.loads(parts[1]) == schema


@pytest.mark.asyncio
async def test_schema_raises_the_recorded_estimate():
    orch, adapter = make_orchestrator()
    adapter.generate = AsyncMock(return_value=GenerateResponse(text='{"verdict":"ok"}'))
    schema = {"type": "object", "properties": {f"field_{i}": {"type": "string"} for i in range(50)}}

    await orch._call_provider("codex", adapter, request_of("task"), phase="synthesis")
    await orch._call_provider(
        "codex",
        adapter,
        GenerateRequest(
            messages=[Message(role="user", content="task")],
            structured_output=StructuredOutputConfig(json_schema=schema),
        ),
        phase="synthesis",
    )

    plain, with_schema = orch._execution_plan["provider_attempts"]
    assert with_schema["estimated_input_tokens"] > plain["estimated_input_tokens"] + 300


def test_usage_without_integer_counts_is_unreported():
    assert _reported_usage({"flag": True, "note": "x"}) is None
    assert _reported_usage({"prompt_tokens": 0}) == {"prompt_tokens": 0}


@pytest.mark.asyncio
async def test_reported_usage_keeps_only_integer_counts():
    orch, adapter = make_orchestrator()
    adapter.generate = AsyncMock(
        return_value=GenerateResponse.model_construct(
            text="ok",
            usage={"prompt_tokens": 10, "note": "DO_NOT_COPY", "flag": True},
        )
    )

    await orch._call_provider("codex", adapter, request_of("task"), phase="draft")

    attempt = orch._execution_plan["provider_attempts"][0]
    assert attempt["reported_usage"] == {"prompt_tokens": 10}
