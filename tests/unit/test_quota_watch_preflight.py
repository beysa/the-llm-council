"""A subscription seat that quota-watch has just seen spent fails over without sending a request."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from typing import TYPE_CHECKING

import pytest

from llm_council.engine.degradation import DegradationAction, DegradationPolicy
from llm_council.providers.base import (
    ErrorType,
    GenerateRequest,
    GenerateResponse,
    Message,
    classify_error,
)
from llm_council.providers.ollama import OllamaKimiProvider
from llm_council.providers.opencode import OpenCodeKimiProvider
from llm_council.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from pathlib import Path


def _iso(moment: dt.datetime) -> str:
    """The format quota-watch writes (JavaScript's toISOString)."""
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def _fingerprint(key: str) -> str:
    """How quota-watch names the account a snapshot was read with (sha256 of the key, 12 hex)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _snapshot(
    folder: Path,
    provider: str,
    *,
    availability: str = "blocked",
    observed_ago: float = 30,
    recovers_in: float | None = 3600,
    schema: int = 1,
    key: str = "sk-test",
) -> None:
    now = dt.datetime.now(dt.timezone.utc)
    data = {
        "schema": schema,
        "provider": provider,
        "account": _fingerprint(key),
        "availability": availability,
        "observedAt": _iso(now - dt.timedelta(seconds=observed_ago)),
        "recoversAt": None
        if recovers_in is None
        else _iso(now + dt.timedelta(seconds=recovers_in)),
        "meters": [],
    }
    (folder / f"{provider}.json").write_text(json.dumps(data), encoding="utf-8")


SEATS = [
    pytest.param(OpenCodeKimiProvider, "opencode-go", "OPENCODE_API_KEY", id="opencode-kimi"),
    pytest.param(OllamaKimiProvider, "ollama", "OLLAMA_API_KEY", id="ollama-kimi"),
]


@pytest.fixture
def requests_sent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[GenerateRequest]:
    """Requests that reached the HTTP layer; quota-watch's folder is a fresh temp folder."""
    sent: list[GenerateRequest] = []

    async def fake_generate(self: object, request: GenerateRequest) -> GenerateResponse:
        sent.append(request)
        return GenerateResponse(text="OK", finish_reason="stop", model="m")

    monkeypatch.setattr(OpenRouterProvider, "generate", fake_generate)
    monkeypatch.setenv("QUOTA_WATCH_DIR", str(tmp_path))
    monkeypatch.delenv("COUNCIL_QUOTA_WATCH", raising=False)
    monkeypatch.delenv("OPENCODE_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    return sent


def _request() -> GenerateRequest:
    return GenerateRequest(messages=[Message(role="user", content="hi")])


@pytest.mark.asyncio
@pytest.mark.parametrize(("seat", "provider", "key_env"), SEATS)
async def test_a_fresh_spent_reading_fails_over_without_a_request(
    seat: type,
    provider: str,
    key_env: str,
    requests_sent: list,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(key_env, "sk-test")
    _snapshot(tmp_path, provider)

    with pytest.raises(Exception) as excinfo:  # noqa: PT011 - the policy reads only the message
        await seat().generate(_request())

    assert requests_sent == []
    assert classify_error(str(excinfo.value)) == ErrorType.BILLING
    assert "no request was sent" in str(excinfo.value)
    policy = DegradationPolicy(fallback_providers={"seat": "next-hop"})
    assert (
        policy.decide("seat", excinfo.value, "draft", remaining_providers=4).action
        == DegradationAction.FALLBACK
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("seat", "provider", "key_env"), SEATS)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param({"observed_ago": 600}, id="reading-older-than-5-minutes"),
        pytest.param({"recovers_in": -60}, id="reset-time-already-passed"),
        pytest.param({"availability": "available"}, id="available"),
        pytest.param({"availability": "unknown"}, id="never-read"),
        pytest.param({"schema": 2}, id="unknown-schema"),
        pytest.param({"observed_ago": -600}, id="reading-from-the-future"),
    ],
)
async def test_any_doubt_sends_the_request(
    seat: type,
    provider: str,
    key_env: str,
    case: dict,
    requests_sent: list,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(key_env, "sk-test")
    _snapshot(tmp_path, provider, **case)

    response = await seat().generate(_request())

    assert isinstance(response, GenerateResponse)
    assert len(requests_sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("seat", "provider", "key_env"), SEATS)
async def test_missing_damaged_or_switched_off_sends_the_request(
    seat: type,
    provider: str,
    key_env: str,
    requests_sent: list,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(key_env, "sk-test")
    await seat().generate(_request())  # no snapshot at all
    (tmp_path / f"{provider}.json").write_text("{not json", encoding="utf-8")
    await seat().generate(_request())
    _snapshot(tmp_path, provider)
    monkeypatch.setenv("COUNCIL_QUOTA_WATCH", "off")
    await seat().generate(_request())
    assert len(requests_sent) == 3


@pytest.mark.asyncio
async def test_one_subscription_does_not_block_the_other(
    requests_sent: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_API_KEY", "sk-test")
    _snapshot(tmp_path, "opencode-go")
    await OllamaKimiProvider().generate(_request())
    assert len(requests_sent) == 1


@pytest.mark.asyncio
async def test_a_local_ollama_server_is_not_judged_by_the_cloud_quota(
    requests_sent: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_API_KEY", "sk-test")
    _snapshot(tmp_path, "ollama")
    await OllamaKimiProvider(base_url="http://localhost:11434/v1").generate(_request())
    assert len(requests_sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("seat", "provider", "key_env"), SEATS)
async def test_a_reading_taken_with_another_key_sends_the_request(
    seat: type,
    provider: str,
    key_env: str,
    requests_sent: list,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(key_env, "sk-test")
    _snapshot(tmp_path, provider, key="sk-another-account")
    await seat().generate(_request())
    assert len(requests_sent) == 1


@pytest.mark.asyncio
async def test_opencode_zen_is_not_judged_by_the_go_quota(
    requests_sent: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-test")
    _snapshot(tmp_path, "opencode-go")
    await OpenCodeKimiProvider(base_url="https://opencode.ai/zen/v1").generate(_request())
    assert len(requests_sent) == 1
