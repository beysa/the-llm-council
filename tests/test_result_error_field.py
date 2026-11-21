"""The top-level ``error`` of a run that ends without schema-valid output.

Incident RC-5: such a run returned ``success: false`` with its reasons only in
``validation_errors`` and ``error`` left as ``None``, so a caller that prints the
field showed "Error: None".
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from llm_council import Council, CouncilConfig
from llm_council.engine.orchestrator import ValidationResult
from llm_council.providers.registry import ProviderRegistry

# conftest's MockProvider answers every phase with '{"result": "mock response"}'.
ANY_OBJECT: dict[str, Any] = {"type": "object"}
NEEDS_VERDICT: dict[str, Any] = {
    "type": "object",
    "properties": {"verdict": {"type": "string"}},
    "required": ["verdict"],
}
TASK = "Review the supplied change"


@pytest.fixture
def make_council(
    mock_registry: ProviderRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[dict[str, Any]], Council]]:
    """Build an offline council on the mock provider, validating against ``schema``."""

    monkeypatch.chdir(tmp_path)

    def build(schema: dict[str, Any]) -> Council:
        return Council(
            config=CouncilConfig(
                providers=["mock"],
                mode="review",
                max_retries=2,
                enable_artifact_store=False,
                enable_health_check=False,
                enable_graceful_degradation=False,
                output_schema=schema,
            )
        )

    with patch("llm_council.engine.orchestrator.get_registry", return_value=mock_registry):
        yield build


@pytest.mark.asyncio
async def test_failed_run_names_first_validation_error_and_attempts(
    make_council: Callable[[dict[str, Any]], Council],
) -> None:
    result = await make_council(NEEDS_VERDICT).run(TASK, "critic")

    assert result.success is False
    assert result.execution_status == "failed"
    assert result.output is None
    assert result.validation_errors
    assert result.synthesis_attempts == 2
    assert result.error
    assert result.validation_errors[0] in result.error
    assert "2 synthesis attempts" in result.error
    assert "\n" not in result.error


@pytest.mark.asyncio
async def test_failed_run_error_stays_one_short_line(
    make_council: Callable[[dict[str, Any]], Council],
) -> None:
    council = make_council(NEEDS_VERDICT)
    long_error = "first line\nsecond line " + "x" * 5000
    never_valid = ValidationResult(ok=False, errors=[long_error, "another error"])

    with patch.object(
        council._orchestrator, "_run_synthesis", AsyncMock(return_value=(never_valid, 1))
    ):
        result = await council.run(TASK, "critic")

    assert result.success is False
    # The full text stays where it was; ``error`` is only the headline.
    assert result.validation_errors == [long_error, "another error"]
    assert result.error
    assert "first line second line" in result.error
    assert "\n" not in result.error
    assert len(result.error) < 300


@pytest.mark.asyncio
async def test_successful_run_keeps_error_none(
    make_council: Callable[[dict[str, Any]], Council],
) -> None:
    result = await make_council(ANY_OBJECT).run(TASK, "critic")

    assert result.success is True
    assert result.output == {"result": "mock response"}
    assert result.validation_errors is None
    assert result.error is None


@pytest.mark.asyncio
async def test_validated_draft_fallback_keeps_error_none(
    make_council: Callable[[dict[str, Any]], Council],
) -> None:
    """A degraded success carries ``validation_errors`` notes; that is not a failure."""

    council = make_council(ANY_OBJECT)

    with patch.object(
        council._orchestrator,
        "_run_synthesis",
        AsyncMock(side_effect=RuntimeError("synthesis timed out")),
    ):
        result = await council.run(TASK, "critic")

    assert result.success is True
    assert result.execution_status == "degraded"
    assert result.validation_errors
    assert result.error is None
