"""`council config --validate` names the keys under `defaults` that nothing reads."""

from __future__ import annotations

import re
from pathlib import Path

from click.testing import Result
from typer.testing import CliRunner

import llm_council.cli.main as cli_main

runner = CliRunner()

_NOT_READ = "not read by this version"

# Every key the command line reads from `defaults`, next to a provider entry.
_READ_KEYS_ONLY = """\
providers:
  - name: openrouter
    default_model: anthropic/claude-opus-5.5

defaults:
  providers:
    - openrouter
  timeout: 120
  max_retries: 3
  enable_degradation: true
  output_format: json
"""


def _validate(home: Path, text: str) -> Result:
    """Write `text` as the default-location config and run `config --validate` on it."""
    config_file = home / ".config" / "llm-council" / "config.yaml"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_bytes(text.encode("utf-8"))
    return runner.invoke(cli_main.app, ["config", "--validate"])


def _unread_lines(result: Result) -> list[str]:
    return [line.strip() for line in result.output.splitlines() if _NOT_READ in line]


def test_names_every_defaults_key_nothing_reads(isolated_home):
    """`models` and `summary_tier` are accepted but have no effect; the user is told so."""
    config = _READ_KEYS_ONLY + "  models:\n    - gpt-6-astra\n  summary_tier: actions\n"

    result = _validate(isolated_home, config)

    assert result.exit_code == 0, result.output
    assert "Configuration is valid." in result.output
    # One line per key, in the order of the file; the five read keys are not named.
    assert _unread_lines(result) == [
        f"defaults.models: {_NOT_READ}",
        f"defaults.summary_tier: {_NOT_READ}",
    ]


def test_unread_key_is_printed_as_written(isolated_home):
    """A key that looks like console markup is named, not interpreted."""
    result = _validate(isolated_home, 'defaults:\n  "[/bold]": 1\n')

    assert result.exit_code == 0, result.output
    assert _unread_lines(result) == [f"defaults.[/bold]: {_NOT_READ}"]


def test_read_keys_alone_get_no_line(isolated_home):
    result = _validate(isolated_home, _READ_KEYS_ONLY)

    assert result.exit_code == 0, result.output
    assert "Configuration is valid." in result.output
    assert _NOT_READ not in result.output


def test_config_without_defaults_is_unchanged(isolated_home):
    result = _validate(isolated_home, "providers:\n  - name: openrouter\n")

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "Configuration is valid."


def test_a_new_config_validates_without_a_line(isolated_home):
    """`config --init` writes only keys this version reads, so its own file is clean."""
    created = runner.invoke(cli_main.app, ["config", "--init"])
    assert created.exit_code == 0, created.output

    result = runner.invoke(cli_main.app, ["config", "--validate"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "Configuration is valid."


def test_a_subagent_name_that_no_run_looks_up_is_named(isolated_home):
    """A misspelt or alias key under providers_by_subagent never applies; say so."""
    config = (
        "defaults:\n"
        "  providers_by_subagent:\n"
        "    reseacher: [claude]\n"
        "    reviewer: [claude]\n"
        "    critic: [claude]\n"
    )

    result = _validate(isolated_home, config)

    assert result.exit_code == 0, result.output
    assert "defaults.providers_by_subagent.reseacher" in result.output
    assert "defaults.providers_by_subagent.reviewer" in result.output
    assert "defaults.providers_by_subagent.critic" not in result.output


def test_no_key_the_cli_reads_is_named(isolated_home):
    """Guard for the key list in `--validate`: wiring a new key up must update it too."""
    source = Path(cli_main.__file__).read_text(encoding="utf-8")
    read_keys = sorted(set(re.findall(r'config_defaults\.get\(\s*"(\w+)"', source)))
    assert read_keys, "no config_defaults.get(...) call found; this guard needs updating"

    result = _validate(isolated_home, "defaults:\n" + "".join(f"  {k}: 1\n" for k in read_keys))

    assert result.exit_code == 0, result.output
    assert _unread_lines(result) == []
