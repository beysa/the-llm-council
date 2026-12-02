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


def test_one_helper_counts_a_native_structured_output_schema():
    orch, _ = make_orchestrator()
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
    request = GenerateRequest(
        messages=[Message(role="user", content="task")],
        structured_output=StructuredOutputConfig(json_schema=schema),
    )
    # The text parts stay text; the schema is counted once, by the shared helper.
    assert _request_text_parts(request) == ["task"]
    with_schema = orch._estimate_input_tokens("codex", ["task"], structured_schema=schema)
    expected = orch._estimate_tokens_for_provider("codex", "task", json.dumps(schema))
    assert with_schema == expected


def test_budget_gate_and_attempt_estimate_agree_on_a_native_schema():
    orch, _ = make_orchestrator()
    schema = {"type": "object", "properties": {f"field_{i}": {"type": "string"} for i in range(50)}}
    system, user = "system prompt", "u" * 3000

    gate = orch._phase_budget_status("codex", "synthesis", system, user, structured_schema=schema)
    no_schema = orch._phase_budget_status("codex", "synthesis", system, user)
    attempt_estimate, _, _ = orch._estimate_input_tokens(
        "codex",
        _request_text_parts(
            GenerateRequest(
                messages=[
                    Message(role="system", content=system),
                    Message(role="user", content=user),
                ]
            )
        ),
        structured_schema=schema,
    )

    assert gate["estimated_input_tokens"] == attempt_estimate
    assert gate["estimated_input_tokens"] > no_schema["estimated_input_tokens"] + 300


def test_profile_selection_passes_the_native_schema_to_the_gate():
    orch, _ = make_orchestrator()
    schema = {"type": "object", "properties": {f"field_{i}": {"type": "string"} for i in range(50)}}

    _, with_schema = orch._select_prompt_profile(
        provider_name="codex",
        phase="synthesis",
        system_prompt="system",
        prompt_builder=lambda profile: "user prompt",
        structured_schema=schema,
    )
    _, without = orch._select_prompt_profile(
        provider_name="codex",
        phase="synthesis",
        system_prompt="system",
        prompt_builder=lambda profile: "user prompt",
    )

    assert with_schema["estimated_input_tokens"] > without["estimated_input_tokens"] + 300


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


@pytest.mark.asyncio
@pytest.mark.parametrize("seat", ["synthetic", "openai/gpt-6.2-astra"])
async def test_synthesis_gate_metrics_and_attempt_count_the_same_native_schema(seat):
    # The OpenRouter seat compiles the schema (drops $schema and numeric bounds) before
    # dispatch: gate, metrics and attempt must all count the compiled schema.
    orch, adapter = make_orchestrator()
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": {
            **{f"field_{i}": {"type": "string"} for i in range(50)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 100},
        },
    }
    adapter.supports = AsyncMock(side_effect=lambda capability: capability == "structured_output")
    adapter.generate = AsyncMock(return_value=GenerateResponse(text='{"field_0":"ok"}'))

    def prepare(subagent):
        orch._subagent_config = {}
        orch._schema = schema
        orch._schema_name = "custom"
        orch._providers = {seat: adapter}
        orch._provider_names = [seat]
        orch._execution_plan = {
            "selected_providers": [seat],
            "required_phases": ["draft", "critique", "synthesis"],
        }

    orch._prepare_run = prepare
    orch._ensure_usable_providers = AsyncMock()
    orch._run_parallel_drafts = AsyncMock(return_value={seat: '{"field_0":"draft"}'})
    orch._run_critique = AsyncMock(return_value="Synthetic critique")

    result = await orch.run("synthetic", "synthetic")

    gate = orch._pending_prompt_decisions[("synthesis", seat)]
    metrics = result.execution_plan["phase_prompt_metrics"]["synthesis"][0]
    attempt = next(
        a for a in result.execution_plan["provider_attempts"] if a["phase"] == "synthesis"
    )
    assert metrics["structured_output"] is True
    assert gate["estimated_input_tokens"] == metrics["estimated_input_tokens"]
    assert attempt["estimated_input_tokens"] == metrics["estimated_input_tokens"]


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
