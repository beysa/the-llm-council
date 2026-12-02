"""Claude Code's terminal usage counts every input token, cached or not.

Anthropic splits input into uncached ``input_tokens``, ``cache_creation_input_tokens``
(written to the prompt cache by this call) and ``cache_read_input_tokens``. A first,
uncached Council prompt arrives almost entirely as cache creation: measured on
2026-12-02, a 616-token request reported ``input_tokens: 2``.
"""

import pytest

from llm_council.providers.cli.claude_code import _normalize_usage


def test_prompt_tokens_include_cache_creation_and_cache_read():
    usage = _normalize_usage(
        {
            "input_tokens": 2,
            "cache_creation_input_tokens": 346,
            "cache_read_input_tokens": 6073,
            "output_tokens": 4,
        }
    )
    assert usage == {"prompt_tokens": 6421, "completion_tokens": 4, "total_tokens": 6425}


def test_first_uncached_prompt_counts_its_cache_creation():
    usage = _normalize_usage(
        {"input_tokens": 2, "cache_creation_input_tokens": 614, "output_tokens": 4}
    )
    assert usage is not None
    assert usage["prompt_tokens"] == 616


def test_plain_usage_without_cache_fields_is_unchanged():
    usage = _normalize_usage({"input_tokens": 11, "output_tokens": 7})
    assert usage == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def test_invalid_cache_creation_count_is_rejected():
    with pytest.raises(RuntimeError, match="invalid terminal usage"):
        _normalize_usage({"input_tokens": 1, "cache_creation_input_tokens": "many"})
