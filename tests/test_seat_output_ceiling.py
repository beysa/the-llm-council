"""A seat's own output ceiling: ``budget.max_output_tokens`` (owner, 2026-12-02).

Gemini 4 Carbon counts its thinking inside ``max_tokens`` and its reasoning effort is a
thinking level, not a token cap: at ``effort: medium`` it spent 23,997 of 24,000 tokens
thinking in a draft (run e7c5ba15) and all 8,000 of a synthesis (V3). A seat's config.yaml
``budget`` block can now name its own output ceiling, sent in every phase in place of the
phase or ``--max-tokens`` ceiling. It applies only where the critique/synthesis input
budget reserves it: in a complete block and below its context window. A failover hop
sends its own ceiling, or the phase one when it names none; the bounded runtime profile
keeps its caps, and the claude and codex CLI seats, which enforce no output limit, get none.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_council.engine.degradation import DegradationPolicy
from llm_council.engine.orchestrator import Orchestrator, OrchestratorConfig
from llm_council.protocol.types import RuntimeProfile
from llm_council.providers.base import GenerateRequest, GenerateResponse, Message

CARBON = "google/gemini-4-carbon"
NEON = "google/gemini-4-neon"
WIDE = {"context_window_tokens": 1_048_576, "chars_per_token": 3.0}
WINDOW = {"context_window_tokens": 50_000, "chars_per_token": 3.0}


def ceiling(value, **block):
    return {**(block or WIDE), "max_output_tokens": value}


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    @asynccontextmanager
    async def slot(*args, **kwargs):
        yield 0.0

    monkeypatch.setattr("llm_council.engine.orchestrator.provider_call_slot", slot)
    monkeypatch.setattr(DegradationPolicy, "BASE_RETRY_DELAY_MS", 0)
    monkeypatch.chdir(tmp_path)


def make(budgets=None, **config):
    with patch("llm_council.engine.orchestrator.get_registry", return_value=MagicMock()):
        orch = Orchestrator(
            [],
            OrchestratorConfig(
                enable_artifacts=False,
                enable_health_check=False,
                provider_budgets=budgets or {},
                **config,
            ),
        )
    orch._execution_plan = {}
    return orch


def adapter(response=None, error=None):
    mock = MagicMock()
    mock.seat_reasoning = None
    mock.seat_reasoning_off = None
    mock.supports = AsyncMock(return_value=False)
    mock.resolve_model = MagicMock(return_value=None)
    if error is not None:
        mock.generate = AsyncMock(side_effect=error)
    else:
        mock.generate = AsyncMock(
            return_value=response or GenerateResponse(text='{"ok": true}', finish_reason="stop")
        )
    return mock


def request(max_tokens=8_000):
    return GenerateRequest(
        messages=[
            Message(role="system", content="Synthesize."),
            Message(role="user", content="evidence"),
        ],
        max_tokens=max_tokens,
    )


def sent_max_tokens(mock):
    return mock.generate.await_args.args[0].max_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["draft", "critique", "synthesis"])
async def test_a_seat_sends_its_own_output_ceiling_in_every_phase(phase):
    orch = make({CARBON: ceiling(32_000)})
    seat = adapter()
    await orch._call_provider(CARBON, seat, request(), phase=phase)
    assert sent_max_tokens(seat) == 32_000


@pytest.mark.asyncio
async def test_the_seat_ceiling_replaces_a_global_max_tokens_too():
    orch = make({CARBON: ceiling(32_000)}, max_tokens=24_000)
    seat = adapter()
    await orch._call_provider(CARBON, seat, request(24_000), phase="synthesis")
    assert sent_max_tokens(seat) == 32_000


@pytest.mark.asyncio
async def test_a_seat_without_the_key_keeps_the_phase_ceiling():
    orch = make({CARBON: ceiling(32_000), NEON: dict(WINDOW)})
    other = adapter()
    await orch._call_provider(NEON, other, request(), phase="synthesis")
    assert sent_max_tokens(other) == 8_000


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, -1, True, "32000", float("nan"), float("inf"), None])
async def test_an_invalid_ceiling_is_ignored(value):
    orch = make({CARBON: ceiling(value)})
    seat = adapter()
    await orch._call_provider(CARBON, seat, request(), phase="synthesis")
    assert sent_max_tokens(seat) == 8_000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        {"max_output_tokens": 32_000},
        {"context_window_tokens": 1_048_576, "max_output_tokens": 32_000},
        {**WIDE, "safety_margin": 1.5, "max_output_tokens": 32_000},
    ],
)
async def test_a_ceiling_in_an_incomplete_block_is_not_sent(block):
    # The input budget could not reserve it (finding 2 of the review).
    orch = make({CARBON: block})
    seat = adapter()
    await orch._call_provider(CARBON, seat, request(), phase="synthesis")
    assert sent_max_tokens(seat) == 8_000


@pytest.mark.parametrize("value", [50_000, 60_000, 10**400])
def test_a_ceiling_as_large_as_the_window_keeps_the_built_in_table(value):
    orch = make({CARBON: ceiling(value, **WINDOW)})
    assert orch._seat_output_ceiling(CARBON) is None
    assert orch._configured_budget(CARBON, "synthesis") is None


@pytest.mark.asyncio
async def test_the_bounded_runtime_profile_keeps_its_caps():
    orch = make({CARBON: ceiling(32_000)}, runtime_profile=RuntimeProfile.BOUNDED)
    seat = adapter()
    await orch._call_provider(CARBON, seat, request(3_000), phase="synthesis")
    assert sent_max_tokens(seat) == 3_000


async def _fail_over(budgets):
    orch = make(
        budgets,
        enable_graceful_degradation=True,
        fallback_providers={CARBON: NEON},
    )
    hop = adapter()
    dead = adapter(error=RuntimeError("invalid api key"))

    def instantiate(names, **_):
        return dict.fromkeys(names, hop), {}

    with (
        patch("asyncio.sleep", new_callable=AsyncMock),
        patch.object(orch, "_instantiate_providers", side_effect=instantiate),
    ):
        await orch._call_provider(CARBON, dead, request(), phase="synthesis", remaining_providers=0)
    return orch, dead, hop


@pytest.mark.asyncio
async def test_a_failover_hop_sends_its_own_ceiling():
    _, dead, hop = await _fail_over({CARBON: ceiling(32_000), NEON: ceiling(48_000)})
    assert sent_max_tokens(dead) == 32_000
    assert sent_max_tokens(hop) == 48_000


@pytest.mark.asyncio
async def test_a_failover_hop_without_a_ceiling_gets_the_phase_one_not_the_seats():
    _, dead, hop = await _fail_over({CARBON: ceiling(32_000)})
    assert sent_max_tokens(dead) == 32_000
    assert sent_max_tokens(hop) == 8_000


@pytest.mark.asyncio
async def test_each_attempt_records_the_ceiling_it_sent():
    orch, _, _ = await _fail_over({CARBON: ceiling(32_000), NEON: ceiling(48_000)})
    attempts = orch._execution_plan["provider_attempts"]
    assert [(a["provider"], a["max_tokens"]) for a in attempts] == [
        (CARBON, 32_000),
        (NEON, 48_000),
    ]


def test_the_input_budget_reserves_the_seat_ceiling_for_output():
    orch = make({CARBON: ceiling(32_000, **WINDOW)})
    budget = orch._configured_budget(CARBON, "synthesis")
    assert budget["output_reserve_tokens"] == 32_000
    assert budget["safe_input_tokens"] == int((50_000 - 32_000) * 0.9)


@pytest.mark.parametrize("seat", ["claude", "codex"])
def test_a_cli_seat_that_enforces_no_output_limit_gets_no_ceiling(seat):
    orch = make({seat: ceiling(32_000, **WINDOW)})
    assert orch._seat_output_ceiling(seat) is None
    assert orch._configured_budget(seat, "synthesis")["output_reserve_tokens"] == 8_000


def test_cli_passes_the_ceiling_through_with_the_budget_block(monkeypatch):
    from llm_council.cli import main

    config = {"providers": [{"name": CARBON, "budget": ceiling(32_000)}]}
    monkeypatch.setattr(main, "_load_config", lambda: config)
    assert main._load_provider_budgets() == {CARBON: ceiling(32_000)}
