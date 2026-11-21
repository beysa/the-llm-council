"""Tests for provider and model list cardinality."""

from __future__ import annotations

import pytest

from llm_council.protocol.types import CouncilConfig

PROVIDERS = ["claude", "codex", "ollama-kimi"]


def test_mismatched_model_count_is_rejected() -> None:
    """A positional model list must have an entry for every provider."""
    with pytest.raises(ValueError) as exc_info:
        CouncilConfig(providers=PROVIDERS, models=["model-a", "model-b"])

    message = str(exc_info.value)
    assert "2 models" in message
    assert "3 providers" in message
    assert "one model for every provider" in message
    assert "one model per provider" in message


def test_single_model_is_shared_by_all_providers() -> None:
    """One model is a valid override for every provider."""
    config = CouncilConfig(providers=PROVIDERS, models=["model-a"])

    assert config.models == ["model-a"]


def test_one_model_per_provider_is_accepted() -> None:
    """Matching provider and model counts retain positional pairing."""
    models = ["model-a", "model-b", "model-c"]
    config = CouncilConfig(providers=PROVIDERS, models=models)

    assert config.models == models


def test_openrouter_accepts_multiple_models() -> None:
    """OpenRouter supports a multi-model council with one provider entry."""
    models = ["model-a", "model-b", "model-c"]
    config = CouncilConfig(providers=["openrouter"], models=models)

    assert config.models == models


def test_absent_model_overrides_are_accepted() -> None:
    """Provider defaults remain valid when no models are supplied."""
    config = CouncilConfig(providers=PROVIDERS, models=None)

    assert config.models is None
