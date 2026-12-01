"""
OpenCode Go provider adapter.

OpenCode Go (https://opencode.ai/v2/docs/console/go/) is a monthly subscription to a
curated set of models -- Kimi, Qwen, GLM, DeepSeek, Gemini 4 Argon and others --
behind one key. Every text model is served on the OpenAI-compatible
``/chat/completions`` contract at ``https://opencode.ai/inference/go/openai/v1``;
OpenCode's Console translates for models whose native API is Anthropic's or
Google's. So, like the Ollama adapter, this one subclasses the OpenRouter provider
and reuses its request building and response parsing. What differs is the
endpoint, the key, the headers OpenCode asks clients to send, and how a spent
allowance is reported.

WHY THIS SEAT EXISTS
--------------------
Go is paid monthly, so a seat on it spends allowance, not per-token money. Since
2026-11-30 the default council's Kimi and Qwen seats start here and fail over
along ``fallbacks:`` in config.yaml, in the owner's priority order OpenCode Go,
then Ollama, then OpenRouter: ``opencode-kimi -> ollama-kimi ->
moonshotai/kimi-k3.1-pro`` and ``opencode-qwen -> qwen/qwen4-max`` (Ollama Cloud
serves no Qwen 4).

A SPENT ALLOWANCE IS NOT A RATE LIMIT
-------------------------------------
Go shares one allowance across its models: a 5-hour window (20% of the monthly
allowance), a weekly limit (50%) and the month. A spent window does not recover
in seconds, so retrying it with backoff only delays the failover. On an HTTP 429
this adapter reads Go's usage endpoint once, and when a meter reports
``rate-limited`` it raises a billing-classified error, which the degradation
policy fails over at once. Any other 429 stays a retryable rate limit. A 403
whose error type is Go's ``EntitlementError`` (the key has no active Go
subscription) is billing too. Any other 400, 403 or 404 (a model Go no longer
serves, a request it refuses) is worded as an unsupported model, which fails over
at once as well. A missing key is worded as an authentication failure for the same
reason: an unclassified error earns one retry and then drops the seat without
failing over.

Structured output is reported ``False`` for the reason given in ``ollama.py``:
the orchestrator's prompt-based JSON path keeps open-weight seats from vanishing
silently on heavy schemas. An answer cut at the token ceiling with nothing in it,
or with an unfinished JSON object the request asked for, is an ``empty_response``
failure, as in ``OpenRouterSeatProvider``; a cut free-text answer is returned and
the orchestrator warns about it. Streaming is not
offered: the council never streams, and a stream would surface Go's errors and
its finish reason during iteration, past the wording and the cut check above.

Environment variables:
    OPENCODE_API_KEY:  Required. The Go key from the OpenCode Console, the key
                       the OpenCode CLI stores with ``/connect``.
    OPENCODE_BASE_URL: Optional. Override the API base URL.
    OPENCODE_MODEL:    Optional. Model of the generic ``opencode`` seat only.
"""

from __future__ import annotations

import contextlib
import os
import time
import uuid
from typing import TYPE_CHECKING, Any, ClassVar

import httpx

from llm_council.providers.base import (
    DoctorResult,
    GenerateResponse,
    ProviderCapabilities,
    UnusableResponseError,
    cut_answer_is_unusable,
    stopped_at_token_ceiling,
)
from llm_council.providers.openrouter import OpenRouterProvider
from llm_council.providers.quota_watch import spent_reason

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from llm_council.providers.base import GenerateRequest

# Truncation length for a response body appended to an error, as in ollama.py.
_ERROR_BODY_MAX_CHARS = 500

# Council subagents ask for low, medium, high or none; several Go models accept a
# different set and may reject the rest. Each model's set comes from Go's model list
# (https://opencode.ai/inference/go/v1/models, capabilities.reasoning.effort) as of
# 2026-11-30, plus medium for the two seat models: Go answered a raw medium with HTTP 200
# on both (2026-11-30 19:57), so it goes out as asked instead of being raised to high,
# which spends the shared allowance faster. none was never sent to Go: the shallowest
# listed level stands in for it. A model not listed here gets the requested effort
# unchanged.
_EFFORT_ORDER = ("none", "low", "medium", "high", "xhigh", "max")
_MODEL_EFFORTS: dict[str, tuple[str, ...]] = {
    "kimi-k3.1-pro": ("low", "medium", "high", "max"),
    "kimi-k3": ("max",),
    "qwen4-max": ("low", "medium", "high", "xhigh"),
}

# Go's usage meters, by the names its usage endpoint gives them.
_METER_NAMES = {
    "rolling": "5-hour limit",
    "weekly": "weekly limit",
    "monthly": "monthly allowance",
}


def _nearest_effort(requested: str, supported: tuple[str, ...]) -> str:
    """The supported effort closest to ``requested``; a tie goes to the deeper one."""
    if requested in supported or requested not in _EFFORT_ORDER:
        return requested
    rank = _EFFORT_ORDER.index(requested)
    return min(
        supported,
        key=lambda effort: (
            abs(_EFFORT_ORDER.index(effort) - rank),
            -_EFFORT_ORDER.index(effort),
        ),
    )


def _error_type(response: httpx.Response) -> str | None:
    """Go's error type, from a body such as ``{"error": {"type": "EntitlementError"}}``."""
    try:
        data = response.json()
    except ValueError:
        return None
    error = data.get("error") if isinstance(data, dict) else None
    kind = error.get("type") if isinstance(error, dict) else None
    return kind if isinstance(kind, str) else None


def _council_version() -> str:
    """This package's version, imported late: the package imports its providers."""
    try:
        from llm_council import __version__
    except Exception:  # pragma: no cover - defensive
        return "unknown"
    return str(__version__)


class OpenCodeGoProvider(OpenRouterProvider):
    """OpenCode Go OpenAI-compatible provider adapter."""

    name: ClassVar[str] = "opencode"
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities(
        streaming=False,  # deliberate: see the module docstring
        tool_use=False,  # council drafts request no tools
        structured_output=False,  # deliberate: prompt-based JSON path (see module docstring)
        multimodal=False,
        max_tokens=None,  # Varies by model
    )

    BASE_URL = "https://opencode.ai/inference/go/openai/v1"
    DEFAULT_MODEL = "kimi-k3.1-pro"
    ENV_API_KEY = "OPENCODE_API_KEY"
    # Generic seat only; None on the pinned seats below, as in ollama.py.
    ENV_MODEL: ClassVar[str | None] = "OPENCODE_MODEL"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        env_model = os.environ.get(self.ENV_MODEL) if self.ENV_MODEL else None
        self._api_key = api_key or os.environ.get(self.ENV_API_KEY)
        base = base_url or os.environ.get("OPENCODE_BASE_URL", self.BASE_URL)
        self._base_url = base.rstrip("/")
        self._default_model = default_model or env_model or self.DEFAULT_MODEL
        self._http_client = http_client
        # Go asks for a stable session id per conversation (routing and prompt caching).
        # An adapter is built per seat per run, so one id covers the seat's phases.
        self._session_id = uuid.uuid4().hex

    def _get_headers(self) -> dict[str, str]:
        """Plain bearer auth plus the client identity and session id Go asks for."""
        if not self._api_key:
            raise ValueError(
                "OpenCode Go authentication failed: OPENCODE_API_KEY is not set. "
                "Copy the Go key from the OpenCode Console (https://opencode.ai) and set "
                "the OPENCODE_API_KEY environment variable."
            )
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"the-llm-council/{_council_version()}",
            "x-opencode-session": self._session_id,
        }

    def _build_request_body(self, request: GenerateRequest) -> dict[str, Any]:
        """The OpenAI-compatible body, with the effort mapped to one the model accepts."""
        body = super()._build_request_body(request)
        effort = body.get("reasoning_effort")
        if effort is None and request.reasoning is not None and not request.reasoning.enabled:
            # --reasoning-profile off: without an effort the model thinks at its own
            # default depth, deeper than high on kimi-k3.1-pro (2026-11-30 probe), so ask
            # for none and let the table below map it to the shallowest listed level.
            effort = "none"
        supported = _MODEL_EFFORTS.get(str(body.get("model")))
        if isinstance(effort, str):
            body["reasoning_effort"] = _nearest_effort(effort, supported) if supported else effort
        return body

    def _usage_url(self) -> str:
        base = self._base_url
        if base.endswith("/openai/v1"):
            base = base[: -len("/openai/v1")]
        return f"{base}/v1/usage"

    async def _read_usage(self) -> dict[str, Any]:
        client = await self._get_client()
        response = await client.get(
            self._usage_url(),
            headers=self._get_headers(),
            timeout=httpx.Timeout(15.0, connect=10.0),
        )
        response.raise_for_status()
        usage = response.json().get("usage")
        return usage if isinstance(usage, dict) else {}

    @staticmethod
    def _spent_meters(usage: dict[str, Any]) -> list[str]:
        """Each spent meter, named with its reset time."""
        spent = []
        for key, meter in usage.items():
            if isinstance(meter, dict) and meter.get("status") == "rate-limited":
                label = _METER_NAMES.get(key, f"{key} limit")
                resets = meter.get("resetsAt")
                spent.append(f"{label} (resets {resets})" if resets else label)
        return spent

    async def _explain_http_error(self, exc: httpx.HTTPStatusError) -> Exception:
        """Word Go's failure so the degradation policy classifies it correctly."""
        status = exc.response.status_code
        body = exc.response.text[:_ERROR_BODY_MAX_CHARS]
        if status == 403 and _error_type(exc.response) == "EntitlementError":
            return RuntimeError(
                f"OpenCode Go payment required: HTTP 403, this key has no Go entitlement: {body}"
            )
        if status == 429:
            try:
                spent = self._spent_meters(await self._read_usage())
            except Exception:
                spent = []
            if spent:
                return RuntimeError(
                    "OpenCode Go usage limit reached: the plan does not include more usage "
                    f"until the {', '.join(spent)} resets (HTTP 429): {body}"
                )
        if status in (400, 403, 404):
            # Go no longer serves the model, or refuses the request: the seat's next hop
            # is another provider, so hand over now instead of after a retry.
            kind = _error_type(exc.response)
            label = f"HTTP {status} {kind}" if kind else f"HTTP {status}"
            return httpx.HTTPStatusError(
                f"OpenCode Go cannot serve this seat ({label}): unsupported model or request. "
                f"{exc}\nResponse body: {body}",
                request=exc.request,
                response=exc.response,
            )
        return httpx.HTTPStatusError(
            f"{exc}\nResponse body: {body}",
            request=exc.request,
            response=exc.response,
        )

    async def generate(
        self, request: GenerateRequest
    ) -> GenerateResponse | AsyncIterator[GenerateResponse]:
        """Generate a response; explain Go's errors and refuse a cut-off answer."""
        if request.stream:
            raise ValueError(
                "The OpenCode Go adapter does not stream: its error wording and its cut-off "
                "check need the whole response. Send the request without stream."
            )
        if "/inference/go" in self._base_url:  # Go's own endpoint, not OpenCode Zen
            reason = spent_reason("opencode-go", self._api_key)
            if reason:
                raise RuntimeError(reason)
        try:
            response = await super().generate(request)
        except httpx.HTTPStatusError as exc:
            raise await self._explain_http_error(exc) from exc

        if (
            isinstance(response, GenerateResponse)
            and stopped_at_token_ceiling(response.finish_reason)
            and cut_answer_is_unusable(response)
        ):
            model = response.model or request.model or self._default_model
            raise UnusableResponseError(
                f"empty_response: OpenCode Go model {model} stopped at the token ceiling "
                f"(finish_reason={response.finish_reason}) before the answer was complete. "
                "Raise --max-tokens (24000 is the standing default for structured subagents) "
                "or shorten the task.",
                response=response,
            )
        return response

    async def doctor(self) -> DoctorResult:
        """Check the key against Go's usage endpoint and report each meter."""
        start_time = time.time()

        if not self._api_key:
            return DoctorResult(
                ok=False,
                message="OPENCODE_API_KEY environment variable not set",
                details={"error": "missing_api_key"},
            )

        try:
            usage = await self._read_usage()
        except httpx.HTTPStatusError as e:
            return DoctorResult(
                ok=False,
                message=f"API error: {e.response.status_code}",
                latency_ms=(time.time() - start_time) * 1000,
                details={
                    "status_code": e.response.status_code,
                    "body": e.response.text[:_ERROR_BODY_MAX_CHARS],
                },
            )
        except Exception as e:
            return DoctorResult(
                ok=False,
                message=f"Connection error: {str(e)}",
                latency_ms=(time.time() - start_time) * 1000,
                details={"error": str(e)},
            )

        spent = self._spent_meters(usage)
        return DoctorResult(
            ok=not spent,
            message=(
                f"OpenCode Go allowance spent: {', '.join(spent)}"
                if spent
                else "OpenCode Go API is accessible"
            ),
            latency_ms=(time.time() - start_time) * 1000,
            details={"usage": usage},
        )


class _OpenCodeSeat(OpenCodeGoProvider):
    """A single-model Go seat with its own council identity.

    Distinct names keep two Go seats from collapsing into one; see ``_OllamaSeat``.
    ``ENV_MODEL`` is None so ``OPENCODE_MODEL`` cannot move these seats.
    """

    ENV_MODEL: ClassVar[str | None] = None


class OpenCodeKimiProvider(_OpenCodeSeat):
    """Moonshot Kimi seat on OpenCode Go."""

    name: ClassVar[str] = "opencode-kimi"
    DEFAULT_MODEL = "kimi-k3.1-pro"


class OpenCodeQwenProvider(_OpenCodeSeat):
    """Alibaba Qwen seat on OpenCode Go."""

    name: ClassVar[str] = "opencode-qwen"
    DEFAULT_MODEL = "qwen4-max"


def _register() -> None:
    """Register the OpenCode Go providers with the global registry."""
    from llm_council.providers.registry import get_registry

    registry = get_registry()
    for adapter in (OpenCodeGoProvider, OpenCodeKimiProvider, OpenCodeQwenProvider):
        with contextlib.suppress(ValueError):
            registry.register_provider(adapter.name, adapter)


_register()
