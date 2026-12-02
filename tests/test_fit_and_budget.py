"""Unabridged-first prompts, fitted compaction and per-seat budgets (owner, 2026-12-02).

A critique or synthesis prompt is sent unabridged when it fits the phase budget. When
it does not, the drafts (and in synthesis the critique) are fitted into the characters
the phase has left: texts shorter than their fair share are sent byte for byte, an
over-long free-text draft keeps its head, its tail and the middle's key lines, and a
JSON draft keeps its verdicts and critical/high items first. The fixed profiles stay
for the bounded runtime profile and as the last resort. A seat's config.yaml budget
block sets realistic critique/synthesis ceilings; a failover hop is checked against
its own ceiling before dispatch.
"""

import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_council.engine.degradation import DegradationPolicy
from llm_council.engine.orchestrator import (
    Orchestrator,
    OrchestratorConfig,
    _fit_free_text,
    _fit_one,
    _fit_texts,
    _strip_json_fence,
)
from llm_council.protocol.types import RuntimeProfile
from llm_council.providers.base import GenerateRequest, GenerateResponse, Message

WIDE = {"context_window_tokens": 272_000, "chars_per_token": 3.31, "cli_overhead_tokens": 4_000}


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


def critique_builder(drafts):
    def build(profile):
        limit = profile.get("draft_limit")
        return "\n\n".join(
            f"Provider: {name}\nDraft:\n{text if limit is None else text[:limit]}"
            for name, text in drafts.items()
        )

    def build_fitted(fitted):
        return "\n\n".join(f"Provider: {name}\nDraft:\n{text}" for name, text in fitted.items())

    return build, build_fitted


# ---- fair share -------------------------------------------------------------------


def test_texts_that_fit_are_returned_byte_for_byte():
    texts = {"a": "x" * 100, "b": "y" * 200}
    fitted, report = _fit_texts(texts, 1_000)
    assert fitted == texts
    assert {entry["strategy"] for entry in report} == {"unabridged"}


def test_fair_share_trims_only_the_bloated_draft():
    # The Cosmos run 2ac95736: four drafts of 6-8k chars and one of 40.6k.
    texts = {
        "kimi": "k" * 6_578,
        "claude": "c" * 7_121,
        "astra": "a" * 6_004,
        "perplexity": "p" * 40_596,
        "gemini": "g" * 8_181,
    }
    fitted, report = _fit_texts(texts, 40_000)
    for name in ("kimi", "claude", "astra", "gemini"):
        assert fitted[name] == texts[name]
    assert len(fitted["perplexity"]) <= 40_000 - (6_578 + 7_121 + 6_004 + 8_181)
    assert sum(len(text) for text in fitted.values()) <= 40_000
    trimmed = [entry for entry in report if entry["strategy"] != "unabridged"]
    assert [entry["provider"] for entry in trimmed] == ["perplexity"]


def test_fair_share_splits_evenly_when_every_text_is_long():
    texts = {name: name * 10_000 for name in ("a", "b", "c")}
    fitted, _ = _fit_texts(texts, 9_000)
    assert all(len(text) <= 3_000 for text in fitted.values())
    assert sum(len(text) for text in fitted.values()) <= 9_000


# ---- free text: head, kept middle lines, tail ---------------------------------------


def long_review() -> str:
    head = "SUMMARY: the change is risky.\n" + "context line\n" * 200
    middle = (
        "filler paragraph about setup\n" * 300
        + "### BCD change breaks the baseline\n"
        + "filler paragraph about logs\n" * 300
        + "2. Enhanced session refuses a passwordless account\n"
        + "more filler\n" * 300
    )
    tail = "background\n" * 100 + "CONCLUSION: request changes before merge.\n"
    return head + middle + tail


@pytest.mark.parametrize("limit", [1_500, 3_000, 6_000, 12_000])
def test_free_text_fit_keeps_head_tail_and_middle_findings_within_limit(limit):
    text = long_review()
    fitted, details = _fit_free_text(text, limit)
    assert len(fitted) <= limit
    assert fitted.startswith("SUMMARY: the change is risky.")
    assert fitted.endswith("CONCLUSION: request changes before merge.\n")
    assert "chars omitted from middle" in fitted
    assert details["omitted_middle_chars"] > 0
    assert "### BCD change breaks the baseline" in fitted
    assert "2. Enhanced session refuses a passwordless account" in fitted
    # A key line inside the head or tail share needs no separate keeping.
    assert details["kept_skeleton_lines"] >= 1


def test_free_text_without_key_lines_gives_their_share_to_head_and_tail():
    text = "a" * 10_000 + "b" * 10_000
    fitted, details = _fit_free_text(text, 4_000)
    assert len(fitted) <= 4_000
    assert details["kept_skeleton_lines"] == 0
    # No middle lines to keep: head and tail use nearly all of the space.
    assert len(fitted) > 3_800


# ---- JSON drafts ----------------------------------------------------------------------


def review_json() -> dict:
    return {
        "verdict": "request_changes",
        "summary": "Two blocking problems.",
        "blocking_issues": ["BCD change breaks the baseline"],
        "issues": [
            {"severity": "low", "title": "typo " + "x" * 400},
            {"severity": "critical", "title": "host name written into the guest registry"},
            {"severity": "medium", "title": "slow test " + "y" * 400},
        ],
        "reasoning": "long reasoning " * 400,
        "dissent": [{"seat": "codex", "point": "BCD risk is overstated"}],
    }


def test_fenced_json_draft_is_detected_and_shrunk_by_priority():
    text = "```json\n" + json.dumps(review_json(), indent=2) + "\n```"
    assert json.loads(_strip_json_fence(text)) == review_json()
    fitted, strategy, _ = _fit_one(text, 1_200)
    assert strategy == "structured_priority"
    assert len(fitted) <= 1_200
    payload = json.loads(fitted)
    assert payload["verdict"] == "request_changes"
    assert payload["blocking_issues"] == ["BCD change breaks the baseline"]
    assert payload["issues"][0]["severity"] == "critical"
    assert payload["dissent"] == review_json()["dissent"]
    assert "_omitted" in payload


def test_json_whose_priority_fields_do_not_fit_falls_back_to_head_and_tail():
    text = json.dumps({"verdict": "v" * 5_000, "summary": "s" * 5_000})
    fitted, strategy, _ = _fit_one(text, 2_000)
    assert strategy == "fair_share_head_tail"
    assert len(fitted) <= 2_000


def test_deeply_nested_json_is_fitted_as_free_text_instead_of_raising():
    text = '{"a": ' + "[" * 5_000 + "]" * 5_000 + "}"
    fitted, strategy, _ = _fit_one(text, 2_000)
    assert strategy == "fair_share_head_tail"
    assert len(fitted) <= 2_000


def test_json_whose_kept_part_would_be_only_omission_notes_falls_back_to_head_and_tail():
    text = json.dumps({"analysis": {"details": "d" * 5_000}})
    fitted, strategy, _ = _fit_one(text, 1_000)
    assert strategy == "fair_share_head_tail"
    assert "d" * 100 in fitted
    low_only = json.dumps({"issues": [{"severity": "low", "title": "t" * 2_000}] * 3})
    _, strategy, _ = _fit_one(low_only, 1_000)
    assert strategy == "fair_share_head_tail"


# ---- configured budgets -------------------------------------------------------------


def test_configured_budget_reserves_output_and_cli_overhead():
    orch = make({"codex": dict(WIDE)})
    budget = orch._configured_budget("codex", "synthesis")
    assert budget is not None
    # (272,000 - 8,000 output - 4,000 overhead) x 0.9 exceeds the 60,000 practical cap.
    assert budget["safe_input_tokens"] == 60_000
    small = make({"codex": {**WIDE, "context_window_tokens": 50_000}})
    assert small._configured_budget("codex", "synthesis")["safe_input_tokens"] == int(
        (50_000 - 8_000 - 4_000) * 0.9
    )
    critique = small._configured_budget("codex", "critique")
    assert critique["safe_input_tokens"] == int((50_000 - 2_000 - 4_000) * 0.9)


@pytest.mark.parametrize(
    "budget",
    [
        {"chars_per_token": 3.0},
        {"context_window_tokens": 100_000},
        {"context_window_tokens": 0, "chars_per_token": 3.0},
        {"context_window_tokens": True, "chars_per_token": 3.0},
        {"context_window_tokens": 100_000, "chars_per_token": 3.0, "safety_margin": 1.5},
        {"context_window_tokens": float("nan"), "chars_per_token": 3.0},
        {"context_window_tokens": float("inf"), "chars_per_token": 3.0},
        {"context_window_tokens": 100_000, "chars_per_token": float("inf")},
        {
            "context_window_tokens": 100_000,
            "chars_per_token": 3.0,
            "practical_cap_tokens": float("inf"),
        },
    ],
)
def test_an_incomplete_budget_block_keeps_the_built_in_table(budget):
    orch = make({"codex": budget})
    assert orch._configured_budget("codex", "synthesis") is None
    assert orch._phase_envelope("codex", "synthesis")["budget_source"].startswith("table:")


def test_configured_budget_leaves_drafts_and_bounded_runs_alone():
    orch = make({"codex": dict(WIDE)})
    assert orch._configured_budget("codex", "draft") is None
    legacy = make()._estimate_tokens_for_provider("codex", "x" * 4_000, phase="draft")
    assert orch._estimate_tokens_for_provider("codex", "x" * 4_000, phase="draft") == legacy
    bounded = make({"codex": dict(WIDE)}, runtime_profile=RuntimeProfile.BOUNDED)
    assert bounded._configured_budget("codex", "synthesis") is None


def test_configured_estimate_uses_the_measured_ratio_and_no_timeout_shrink():
    orch = make({"claude": {**WIDE, "chars_per_token": 1.89}})
    estimate, method, _ = orch._estimate_tokens_for_provider(
        "claude", "x" * 1_890, phase="critique"
    )
    assert estimate == 1_000
    assert method == "chars_div_1.89_configured"
    envelope = orch._phase_envelope("claude", "critique")
    assert envelope["effective_envelope_tokens"] == envelope["safe_envelope_tokens"]
    assert envelope["budget_source"] == "config:claude"


# ---- profile selection -------------------------------------------------------------


def test_a_prompt_that_fits_is_sent_unabridged_and_not_recorded_as_compaction():
    orch = make()
    drafts = {"a": "finding " * 300, "b": "other " * 300}
    build, build_fitted = critique_builder(drafts)
    prompt, meta = orch._select_prompt_profile(
        provider_name="codex",
        phase="critique",
        system_prompt="Review drafts",
        prompt_builder=build,
        fit_texts=drafts,
        fit_builder=build_fitted,
    )
    assert meta["strategy"] == "unabridged"
    assert meta["compacted"] is False
    assert prompt == build({"draft_limit": None})
    assert "phase_prompt_compaction" not in orch._execution_plan


def test_an_overflow_is_fitted_to_the_real_remaining_budget_not_the_fixed_profiles():
    # 50,000-token window: the critique ceiling is (50,000 - 2,000 - 4,000) x 0.9 = 39,600
    # tokens of 3 chars, so about 118k chars. The drafts total about 140k chars.
    orch = make({"codex": {**WIDE, "context_window_tokens": 50_000, "chars_per_token": 3.0}})
    drafts = {
        "short": "short draft " * 500,
        "long1": long_review() * 6,
        "long2": long_review() * 6,
    }
    build, build_fitted = critique_builder(drafts)
    prompt, meta = orch._select_prompt_profile(
        provider_name="codex",
        phase="critique",
        system_prompt="Review drafts",
        prompt_builder=build,
        fit_texts=drafts,
        fit_builder=build_fitted,
    )
    assert meta["strategy"] == "fitted"
    assert meta["over_budget"] is False
    assert meta["evidence_compacted"] is True
    # Uses most of the budget, far above the 3 x 1,800 chars of the old first profile.
    assert len(prompt) > 100_000
    assert drafts["short"].strip() in prompt
    report = {entry["provider"]: entry for entry in meta["fit_report"]}
    assert report["short"]["strategy"] == "unabridged"
    assert report["long1"]["strategy"] == "fair_share_head_tail"
    assert orch._execution_plan["phase_prompt_compaction"]["critique"][0]["strategy"] == "fitted"
    assert any("texts were shortened" in warning for warning in orch._execution_plan["warnings"])


def test_when_the_fixed_part_alone_overflows_the_fixed_profiles_still_run():
    orch = make({"codex": {**WIDE, "context_window_tokens": 20_000, "chars_per_token": 3.0}})
    drafts = {"a": "draft " * 2_000}
    huge_context = "c" * 200_000

    def build(profile):
        limit = profile.get("draft_limit")
        text = drafts["a"] if limit is None else drafts["a"][:limit]
        return huge_context + text

    _, meta = orch._select_prompt_profile(
        provider_name="codex",
        phase="critique",
        system_prompt="Review drafts",
        prompt_builder=build,
        fit_texts=drafts,
        fit_builder=lambda fitted: huge_context + fitted["a"],
    )
    assert meta["strategy"] == "legacy_profile"


def test_a_fit_that_would_leave_texts_unusably_short_falls_back_to_the_fixed_profiles():
    # Critique ceiling (20,000 - 2,000 - 4,000) x 0.9 = 12,600 tokens of 3 chars = 37,800
    # chars. The context leaves about 100 chars for two drafts: a "fit" would send each
    # draft as ~50 chars, and synthesis refuses empty evidence.
    orch = make({"codex": {**WIDE, "context_window_tokens": 20_000, "chars_per_token": 3.0}})
    drafts = {"a": "a" * 5_000, "b": "b" * 5_000}
    huge_context = "c" * (37_800 - len("Review drafts") - 2 - 100)

    def build(profile):
        limit = profile.get("draft_limit")
        return huge_context + "".join(
            "\n" + (text if limit is None else text[:limit]) for text in drafts.values()
        )

    _, meta = orch._select_prompt_profile(
        provider_name="codex",
        phase="critique",
        system_prompt="Review drafts",
        prompt_builder=build,
        fit_texts=drafts,
        fit_builder=lambda fitted: huge_context + "".join("\n" + t for t in fitted.values()),
    )
    assert meta["strategy"] == "legacy_profile"


def test_lossless_json_compaction_far_below_the_minimum_is_still_a_usable_fit():
    # About 2,000 chars are left for two drafts, so each gets a 1,000-char share. The
    # whitespace-padded JSON draft compacts losslessly to under 50 chars: a usable fit.
    orch = make({"codex": {**WIDE, "context_window_tokens": 20_000, "chars_per_token": 3.0}})
    padded = '{"verdict": "approve",' + " " * 3_000 + '"issues": []}'
    drafts = {"j": padded, "b": "b" * 5_000}
    huge_context = "c" * (37_800 - len("Review drafts") - 2 - 2_000)

    def build(profile):
        limit = profile.get("draft_limit")
        return huge_context + "".join(
            "\n" + (text if limit is None else text[:limit]) for text in drafts.values()
        )

    prompt, meta = orch._select_prompt_profile(
        provider_name="codex",
        phase="critique",
        system_prompt="Review drafts",
        prompt_builder=build,
        fit_texts=drafts,
        fit_builder=lambda fitted: huge_context + "".join("\n" + t for t in fitted.values()),
    )
    assert meta["strategy"] == "fitted"
    report = {entry["provider"]: entry for entry in meta["fit_report"]}
    assert report["j"]["strategy"] == "structured_priority"
    assert report["j"]["delivered_chars"] < 200
    assert report["j"]["share_chars"] == 1_000
    assert '{"verdict": "approve", "issues": []}' in prompt


def test_the_bounded_runtime_profile_keeps_the_fixed_first_profile():
    orch = make(runtime_profile=RuntimeProfile.BOUNDED)
    draft = "synthetic finding " * 150
    _, meta = orch._select_prompt_profile(
        provider_name="openai",
        phase="critique",
        system_prompt="Review drafts",
        prompt_builder=lambda profile: orch._compact_text(draft, profile.get("draft_limit")),
        fit_texts={"a": draft},
        fit_builder=lambda fitted: fitted["a"],
    )
    assert meta["strategy"] == "legacy_profile"
    assert meta["profile_index"] == 0
    assert meta["compacted"] is True


# ---- failover hop budget -------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_failover_hop_over_its_own_budget_is_skipped_before_dispatch():
    orch = make(
        {"ollama-kimi": {"context_window_tokens": 20_000, "chars_per_token": 3.0}},
        enable_graceful_degradation=True,
        fallback_providers={"codex": "ollama-kimi"},
    )
    hop = MagicMock()
    hop.supports = AsyncMock(return_value=False)
    hop.generate = AsyncMock(return_value=GenerateResponse(text="should not run"))
    dead = MagicMock()
    dead.supports = AsyncMock(return_value=False)
    dead.generate = AsyncMock(side_effect=RuntimeError("invalid api key"))
    request = GenerateRequest(
        messages=[
            Message(role="system", content="Synthesize."),
            Message(role="user", content="evidence " * 8_000),
        ]
    )

    def instantiate(names, **_):
        return dict.fromkeys(names, hop), {}

    with (
        patch("asyncio.sleep", new_callable=AsyncMock),
        patch.object(orch, "_instantiate_providers", side_effect=instantiate),
        pytest.raises(RuntimeError, match="failover to ollama-kimi skipped"),
    ):
        await orch._call_provider("codex", dead, request, phase="synthesis", remaining_providers=0)

    hop.generate.assert_not_called()
    record = orch._execution_plan["failover_over_budget"][0]
    assert record["provider"] == "ollama-kimi"
    assert record["budget_source"] == "config:ollama-kimi"
    # A hop that was never sent is not reported as a failover.
    assert "failovers" not in orch._execution_plan


@pytest.mark.asyncio
async def test_an_over_budget_hop_hands_over_to_the_next_untried_hop_of_the_chain():
    orch = make(
        {
            "ollama-kimi": {"context_window_tokens": 20_000, "chars_per_token": 3.0},
            "moonshotai/kimi-k3.1-pro": dict(WIDE),
        },
        enable_graceful_degradation=True,
        fallback_providers={"codex": "ollama-kimi", "ollama-kimi": "moonshotai/kimi-k3.1-pro"},
    )
    hops = {}
    for name in ("ollama-kimi", "moonshotai/kimi-k3.1-pro"):
        hop = MagicMock()
        hop.supports = AsyncMock(return_value=False)
        hop.generate = AsyncMock(return_value=GenerateResponse(text=f"answer from {name}"))
        hops[name] = hop
    dead = MagicMock()
    dead.supports = AsyncMock(return_value=False)
    dead.generate = AsyncMock(side_effect=RuntimeError("invalid api key"))
    request = GenerateRequest(
        messages=[
            Message(role="system", content="Synthesize."),
            Message(role="user", content="evidence " * 8_000),
        ]
    )

    def instantiate(names, **_):
        return {name: hops[name] for name in names}, {}

    with (
        patch("asyncio.sleep", new_callable=AsyncMock),
        patch.object(orch, "_instantiate_providers", side_effect=instantiate),
    ):
        response = await orch._call_provider(
            "codex", dead, request, phase="synthesis", remaining_providers=0
        )

    assert response.text == "answer from moonshotai/kimi-k3.1-pro"
    hops["ollama-kimi"].generate.assert_not_called()
    skipped = orch._execution_plan["failover_over_budget"]
    assert [entry["provider"] for entry in skipped] == ["ollama-kimi"]
    sent = orch._execution_plan["failovers"]
    assert [entry["provider"] for entry in sent] == ["moonshotai/kimi-k3.1-pro"]
    assert "codex" not in orch._provider_init_errors


# ---- config loading ------------------------------------------------------------------


def test_cli_loads_budget_blocks_apart_from_adapter_kwargs(monkeypatch):
    from llm_council.cli import main

    config = {
        "providers": [
            {"name": "codex", "default_model": "gpt-6-astra", "budget": dict(WIDE)},
            {"name": "claude", "default_model": "claude-fable-5-2"},
        ]
    }
    monkeypatch.setattr(main, "_load_config", lambda: config)
    assert main._load_provider_budgets() == {"codex": WIDE}
    assert "budget" not in main._load_provider_configs()["codex"]
