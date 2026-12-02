"""Dense, high-signal answer rules in the phase prompts (item C, owner + Hermes 2026-12-02).

Critique and synthesis get the full rules: decision and strongest evidence-backed
objections first, weight in the schemas' own terms, each point once. Drafts get only
the light form (conclusion first, each point once). No schema changes: the assessor
keeps its required confidence, and the built-in reviewer's evidence boundary stays,
with the rules after it.
"""

from contextlib import asynccontextmanager
from unittest.mock import MagicMock, patch

import pytest

from llm_council.engine.degradation import DegradationPolicy
from llm_council.engine.orchestrator import (
    _DENSE_ANSWER_RULES,
    _DENSE_DRAFT_RULES,
    Orchestrator,
    OrchestratorConfig,
)
from llm_council.providers.base import GenerateResponse
from llm_council.schemas import load_schema


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    @asynccontextmanager
    async def slot(*args, **kwargs):
        yield 0.0

    monkeypatch.setattr("llm_council.engine.orchestrator.provider_call_slot", slot)
    monkeypatch.setattr(DegradationPolicy, "BASE_RETRY_DELAY_MS", 0)
    monkeypatch.chdir(tmp_path)


class Capture:
    def __init__(self):
        self.requests = []

    async def supports(self, capability: str) -> bool:
        return capability == "structured_output"

    def resolve_model(self, model):
        return model

    async def generate(self, request):
        self.requests.append(request)
        return GenerateResponse(text='{"ok": true}')


def prepared(subagent: str):
    with patch("llm_council.engine.orchestrator.get_registry", return_value=MagicMock()):
        orch = Orchestrator(
            ["fake"],
            OrchestratorConfig(
                enable_artifacts=False,
                enable_health_check=False,
                enable_graceful_degradation=False,
                max_retries=1,
            ),
        )
        orch._prepare_run(subagent)
    adapter = Capture()
    orch._providers = {"fake": adapter}
    orch._provider_names = ["fake"]
    orch._task = "Review the change."
    return orch, adapter


async def system_prompt(subagent: str, phase: str) -> str:
    orch, adapter = prepared(subagent)
    drafts = {"a": "Verdict: approve. Finding one.", "b": "Verdict: reject. Finding two."}
    with patch("asyncio.sleep"):
        try:
            if phase == "draft":
                await orch._generate_draft("fake", adapter)
            elif phase == "critique":
                await orch._run_critique(drafts)
            else:
                await orch._run_synthesis(drafts, "Critique: finding two is supported.")
        except Exception:
            pass  # the canned answer may fail validation; the request is captured
    assert adapter.requests, f"no {phase} request was sent"
    return adapter.requests[0].messages[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize("subagent", ["critic", "planner"])
@pytest.mark.parametrize("phase", ["critique", "synthesis"])
async def test_critique_and_synthesis_carry_the_full_rules_last(subagent, phase):
    prompt = await system_prompt(subagent, phase)
    assert prompt.endswith(_DENSE_ANSWER_RULES)
    assert _DENSE_DRAFT_RULES not in prompt


@pytest.mark.asyncio
async def test_drafts_carry_only_the_light_rules_after_the_subagent_prompt():
    orch, _ = prepared("planner")
    prompt = await system_prompt("planner", "draft")
    assert prompt.endswith(_DENSE_DRAFT_RULES)
    assert _DENSE_ANSWER_RULES not in prompt
    # The subagent's own prompt comes first, unchanged.
    own = prompt[: -len(_DENSE_DRAFT_RULES)].rstrip()
    assert own
    assert orch._execution_plan["system_prompt_configured"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["critique", "synthesis"])
async def test_the_reviewer_evidence_boundary_stays_and_precedes_the_rules(phase):
    orch, _ = prepared("critic")
    boundary = orch._review_evidence_boundary()
    prompt = await system_prompt("critic", phase)
    assert boundary in prompt
    assert prompt.index(boundary) < prompt.index(_DENSE_ANSWER_RULES)


@pytest.mark.asyncio
async def test_synthesis_keeps_its_json_and_dissent_instructions():
    prompt = await system_prompt("critic", "synthesis")
    assert "Return ONLY valid JSON that matches the provided schema." in prompt
    assert "record every dissenting seat in the `dissent`" in prompt


def test_the_rules_invent_no_label_and_ask_for_no_confidence():
    for rules in (_DENSE_ANSWER_RULES, _DENSE_DRAFT_RULES):
        assert "BLOCKING" not in rules
        assert "BLOCKER" not in rules
        assert "confidence" not in rules.lower()
    assert "blocking issue" in _DENSE_ANSWER_RULES
    assert "critical, high, medium or low" in _DENSE_ANSWER_RULES


def test_the_rules_keep_schema_obligations_and_sequences():
    # Deduplication never empties a required field, a summary or a seat's dissent.
    assert "still fill every field the output schema requires" in _DENSE_ANSWER_RULES
    assert "keep each summary it asks for" in _DENSE_ANSWER_RULES
    # Dissent only where the schema has the field, and only for dissenting seats: seven
    # schemas forbid extra properties and have no dissent field.
    assert (
        "Where the output format provides for dissent, keep a separate entry for each "
        "dissenting seat" in _DENSE_ANSWER_RULES
    )
    assert "still fill every field your output format requires" in _DENSE_DRAFT_RULES
    # Only findings-like lists are ranked; ordered steps keep their order.
    assert "Order lists of findings, issues, risks and objections" in _DENSE_ANSWER_RULES
    assert "keep steps, procedures, attack chains and other sequences in their own order" in (
        _DENSE_ANSWER_RULES
    )


def test_no_schema_contract_changes():
    assessor = load_schema("assessor")
    assert "confidence" in assessor["required"]
    reviewer = load_schema("reviewer")
    assert "blocking_issues" in reviewer["properties"]
