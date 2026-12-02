"""
CLI entry point for LLM Council.

Commands:
    council run <subagent> <task>  - Run a council task
    council eval <dataset>         - Run a dataset-driven evaluation
    council eval-compare           - Compare named runtime variants on one dataset
    council eval-import-pr         - Import PR review material into local-only storage
    council storage <command>      - Inspect or migrate council artifact storage
    council doctor                  - Check provider status
    council config                  - Manage configuration
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import io
import json
import locale
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from functools import wraps
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Annotated, Any

import click
import httpx
import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from llm_council import __version__
from llm_council.engine.orchestrator import runtime_identity
from llm_council.eval_import import import_github_pr_review
from llm_council.evaluation import (
    EvalComparisonReport,
    EvalReport,
    load_eval_dataset,
    load_eval_variants,
    run_eval_comparison,
    run_eval_dataset,
)
from llm_council.protocol.types import (
    FILE_STATUS_INCLUDED,
    ReasoningProfile,
    RuntimeProfile,
    check_model_count,
)
from llm_council.providers.concurrency import provider_call_slot
from llm_council.storage.artifacts import ArtifactStore

if TYPE_CHECKING:
    from llm_council.engine.orchestrator import CouncilResult
    from llm_council.protocol.types import CouncilConfig

# Global state for CLI context
_cli_state: dict[str, Any] = {
    "quiet": False,
    "debug": False,
    "no_color": False,
    "config_path": None,
}


def _get_console(*, stderr: bool = False) -> Console:
    """Get console with current settings."""
    return Console(
        no_color=_cli_state["no_color"],
        force_terminal=None if not _cli_state["no_color"] else False,
        stderr=stderr,
    )


def _print(message: str, **kwargs: Any) -> None:
    """Print message unless quiet mode is enabled."""
    if not _cli_state["quiet"]:
        _get_console().print(message, **kwargs)


def _warn(message: str, **kwargs: Any) -> None:
    """Print warnings to stderr so stdout stays machine-readable."""
    if not _cli_state["quiet"]:
        _get_console(stderr=True).print(message, **kwargs)


def _setup_logging() -> None:
    """Configure logging based on debug flag."""
    if _cli_state["debug"]:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            stream=sys.stderr,
        )
        logging.getLogger("llm_council").setLevel(logging.DEBUG)


def _version_callback(value: bool) -> None:
    """Handle --version flag."""
    if value:
        print(f"LLM Council v{__version__}")
        raise typer.Exit()


_ON_WINDOWS = os.name == "nt"  # a module constant, so tests can take the Windows path anywhere


class _CouncilTyper(typer.Typer):
    """``typer.Typer`` whose console entry point leaves ``$VAR``/``%VAR%`` in arguments alone.

    On Windows, Typer passes ``sys.argv`` through click's ``_expand_args``, which expands
    environment variables as well as ``~`` and wildcards. That turned a typed
    ``'${OPENROUTER_API_KEY}'`` into the key itself before any council code ran, so
    ``config --set`` wrote it to disk. Shells already expand the variables a user did not
    quote, so only that step is dropped. ``~`` and wildcards are expanded as before, since
    cmd.exe and PowerShell do neither for ``~/notes.md`` or a single-match ``*.md``.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        argv = args[0] if args else kwargs.get("args")
        # Only a call that leaves argv to click (the console script's `app()`) is changed;
        # an explicit windows_expand_args is the caller's own choice.
        if _ON_WINDOWS and argv is None and "windows_expand_args" not in kwargs:
            expanded = click.utils._expand_args(sys.argv[1:], env=False)
            if args:
                args = (expanded, *args[1:])
            else:
                kwargs["args"] = expanded
            kwargs["windows_expand_args"] = False
        return super().__call__(*args, **kwargs)


app = _CouncilTyper(
    name="council",
    help="Multi-LLM Council Framework - Orchestrate multiple LLM backends",
    no_args_is_help=True,
)
storage_app = typer.Typer(
    help="Inspect and migrate council artifact storage.",
    no_args_is_help=True,
)
app.add_typer(storage_app, name="storage")


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show version and exit",
        ),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress non-essential output"),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable debug logging"),
    ] = False,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Custom config file path"),
    ] = None,
    no_color: Annotated[
        bool,
        typer.Option("--no-color", help="Disable colored output"),
    ] = False,
) -> None:
    """Multi-LLM Council Framework - Orchestrate multiple LLM backends."""
    _cli_state["quiet"] = quiet
    _cli_state["debug"] = debug
    _cli_state["no_color"] = no_color
    _cli_state["config_path"] = config_path
    _setup_logging()
    # A pipe's codepage can lack a character (cp1254 has no U+2264). Escape it, as stderr does,
    # rather than lose a finished run's result to the print.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")


# Agent aliases for backwards compatibility (deprecated -> new agent, mode)
AGENT_ALIASES: dict[str, tuple[str, str | None]] = {
    "implementer": ("drafter", "impl"),
    "architect": ("drafter", "arch"),
    "test-designer": ("drafter", "test"),
    "reviewer": ("critic", "review"),
    "red-team": ("critic", "security"),
    "assessor": ("planner", "assess"),
    "shipper": ("synthesizer", None),
}


def _resolve_agent_alias(subagent: str, mode: str | None = None) -> tuple[str, str | None, bool]:
    """Resolve deprecated agent names to new consolidated agents.

    Returns:
        Tuple of (agent_name, mode, was_deprecated)
    """
    if subagent in AGENT_ALIASES:
        new_agent, default_mode = AGENT_ALIASES[subagent]
        return new_agent, mode or default_mode, True
    return subagent, mode, False


def _get_config_file() -> Path:
    """Get the config file path.

    If a custom path is specified via --config, validates it is within
    allowed directories (home dir or current working directory).
    """
    if _cli_state["config_path"]:
        custom_path = Path(_cli_state["config_path"]).resolve()
        # Security: Ensure config path is within reasonable boundaries
        home = Path.home().resolve()
        cwd = Path.cwd().resolve()
        try:
            # Check if path is under home or cwd
            custom_path.relative_to(home)
        except ValueError:
            try:
                custom_path.relative_to(cwd)
            except ValueError:
                # Path is outside allowed directories - only allow if it exists
                # and is a regular file (not a device, symlink to sensitive file, etc.)
                if not custom_path.exists():
                    raise FileNotFoundError(f"Config file not found: {custom_path}")
        return custom_path
    return Path.home() / ".config" / "llm-council" / "config.yaml"


def _read_config_text(config_file: Path) -> str:
    """The config file's text: UTF-8, or the locale encoding it used to be read with."""
    data = config_file.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode(locale.getpreferredencoding(False))


def _load_config(*, expand_env: bool = True) -> dict[str, Any]:
    """Load full config from file if it exists.

    ``${VAR}`` references are expanded for use; ``expand_env=False`` gives the values as
    written, for anything shown to the user.
    """
    config_file = _get_config_file()
    if not config_file.exists():
        return {}

    try:
        raw = _read_config_text(config_file)
        if expand_env:
            # On Windows os.path.expandvars (ntpath) copies text between single quotes as
            # it is, so one apostrophe in a comment stopped every later ${VAR}. NUL cannot
            # occur in YAML or in an env value, so it stands in for "'" meanwhile.
            raw = os.path.expandvars(raw.replace("'", "\0")).replace("\0", "'")
        return yaml.safe_load(raw) or {}
    except (yaml.YAMLError, OSError):
        return {}


def _load_config_defaults() -> dict[str, Any]:
    """Load defaults section from config file."""
    config = _load_config()
    defaults = config.get("defaults", {})
    return defaults if isinstance(defaults, dict) else {}


def _default_providers_for(config_defaults: dict[str, Any], subagent: str) -> list[str]:
    """The providers of a run without ``--providers``: the subagent's own list, if any.

    ``defaults.providers_by_subagent`` maps a subagent to a provider list that replaces
    ``defaults.providers`` for it, for example a research seat in place of a code seat::

        defaults:
          providers: [claude, codex, google/gemini-4-carbon, opencode-kimi, opencode-qwen]
          providers_by_subagent:
            researcher: [claude, codex, google/gemini-4-carbon, opencode-kimi, perplexity/sonar-pro]

    An entry that is not a non-empty list of names is ignored.
    """
    listed = _providers_by_subagent(config_defaults).get(subagent)
    if listed:
        return listed
    providers: list[str] = config_defaults.get("providers", ["openrouter"])
    return providers


def _providers_by_subagent(config_defaults: dict[str, Any]) -> dict[str, list[str]]:
    """``defaults.providers_by_subagent`` without its malformed entries.

    A run hands this to the council, so a router's follow-up and every eval case get
    their own subagent's list too; an explicit provider list replaces it with ``{}``.
    """
    by_subagent = config_defaults.get("providers_by_subagent")
    if not isinstance(by_subagent, dict):
        return {}
    return {
        str(subagent): [name.strip() for name in listed]
        for subagent, listed in by_subagent.items()
        if _is_provider_list(listed)
    }


def _is_provider_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(name, str) and name.strip() for name in value)
    )


def _providers_by_subagent_problems(by_subagent: Any) -> list[str]:
    """One line for each entry of ``defaults.providers_by_subagent`` that no run uses."""
    from llm_council.subagents import list_subagents

    prefix = "defaults.providers_by_subagent"
    if not isinstance(by_subagent, dict):
        return [f"{prefix}: not a mapping of subagent names to provider lists; ignored"]
    known = set(list_subagents()) - set(AGENT_ALIASES)
    problems: list[str] = []
    for name, listed in by_subagent.items():
        if name in AGENT_ALIASES:
            problems.append(f"{prefix}.{name}: an alias; runs look up '{AGENT_ALIASES[name][0]}'")
        elif name not in known:
            problems.append(f"{prefix}.{name}: no such subagent; ignored")
        elif not _is_provider_list(listed):
            problems.append(f"{prefix}.{name}: not a list of provider names; ignored")
    return problems


def _load_provider_configs() -> dict[str, dict[str, Any]]:
    """Extract per-provider configs from config file.

    Reads the ``providers`` list from config.yaml and returns a
    dict keyed by provider name with constructor kwargs
    (e.g. ``api_key`` and ``default_model``).

    Example config.yaml::

        providers:
          - name: openai
            default_model: gpt-6.1-sol
          - name: gemini
            default_model: gemini-3.1-pro-preview
          - name: google/gemini-4-carbon
            reasoning:
              effort: medium
            reasoning_off:
              effort: low

    Returns::

        {"openai": {"api_key": "sk-...", "default_model": "gpt-6.1-sol"},
         "gemini": {"api_key": "AIza...", "default_model": "gemini-3.1-pro-preview"},
         "google/gemini-4-carbon": {"reasoning": {"effort": "medium"},
                                    "reasoning_off": {"effort": "low"}}}
    """
    config = _load_config()
    providers_list = config.get("providers", [])
    if not isinstance(providers_list, list):
        return {}

    result: dict[str, dict[str, Any]] = {}
    for entry in providers_list:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not name or not isinstance(name, str):
            continue
        # Forward known constructor kwargs only
        kwargs: dict[str, Any] = {}
        if "api_key" in entry:
            kwargs["api_key"] = entry["api_key"]
        if "default_model" in entry:
            kwargs["default_model"] = entry["default_model"]
        # A slash name is an OpenRouter seat whose name is the model id. Only those take a
        # reasoning budget: a native adapter has no such kwarg and would fail to start.
        if "/" in name and isinstance(entry.get("reasoning"), dict):
            kwargs["reasoning"] = dict(entry["reasoning"])
        # What the seat sends when the run asks for no reasoning (see seat_reasoning_object).
        if "/" in name and isinstance(entry.get("reasoning_off"), dict):
            kwargs["reasoning_off"] = dict(entry["reasoning_off"])
        if kwargs:
            result[name] = kwargs
    return result


def _load_provider_budgets() -> dict[str, dict[str, Any]]:
    """Extract per-seat critique/synthesis input budgets from config.

    Reads the optional ``budget`` block of each ``providers`` entry. It is kept apart
    from the constructor kwargs: no adapter accepts it::

        providers:
          - name: codex
            default_model: gpt-6-astra
            budget:
              context_window_tokens: 272000
              context_window_source: ~/.codex/models_cache.json
              chars_per_token: 3.31
              cli_overhead_tokens: 4000
              practical_cap_tokens: 60000

    An optional ``max_output_tokens`` is the seat's own output ceiling, sent in every
    phase in place of the phase or ``--max-tokens`` ceiling, except on the claude and
    codex CLI seats, which enforce none. It applies only in a complete block (a valid
    ``context_window_tokens`` and ``chars_per_token``) and below that window, where the
    critique/synthesis input budget reserves it (``Orchestrator._seat_output_ceiling``).
    """
    config = _load_config()
    providers_list = config.get("providers", [])
    if not isinstance(providers_list, list):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for entry in providers_list:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        budget = entry.get("budget")
        if isinstance(name, str) and name and isinstance(budget, dict):
            result[name] = dict(budget)
    return result


def _load_fallback_providers() -> dict[str, str]:
    """Extract the last-resort failover map from config.

    Reads a top-level ``fallbacks`` mapping of provider -> replacement provider::

        fallbacks:
          claude: anthropic/claude-opus-5.5
          codex: openai/gpt-6.1-sol
          sakana: sakana/fugu-ultra

    A replacement containing ``/`` is instantiated as an OpenRouter virtual
    provider, so this is how a native subscription seat falls back to the same
    model over an API key when the CLI path dies. Nothing checks that it IS the
    same model (a re-pinned seat keeps its old target), so every failover is
    reported instead: provider_errors names the seat and its replacement,
    execution_plan.failovers records the model asked, and the run is degraded.

    Kept separate from ``providers[].*`` on purpose: entries there are forwarded
    to the adapter constructor as kwargs, and an unexpected key would raise a
    TypeError and take the provider down instead of protecting it.
    """
    config = _load_config()
    raw = config.get("fallbacks", {})
    if not isinstance(raw, dict):
        return {}

    result: dict[str, str] = {}
    for name, target in raw.items():
        if isinstance(name, str) and isinstance(target, str) and name and target:
            result[name.strip()] = target.strip()
    return result


def _get_nested_value(data: dict[str, Any], key: str) -> Any:
    """Get a nested value using dot notation (e.g., 'defaults.timeout')."""
    parts = key.split(".")
    current = data
    for part in parts:
        if isinstance(current, dict):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, list):
            try:
                idx = int(part)
                current = current[idx]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return current


def _set_nested_value(data: dict[str, Any], key: str, value: Any) -> None:
    """Set a nested value using dot notation."""
    parts = key.split(".")
    current = data
    for part in parts[:-1]:
        if part not in current:
            current[part] = {}
        current = current[part]

    # Parse value if it looks like JSON
    final_value = value
    if isinstance(value, str):
        try:
            final_value = json.loads(value)
        except json.JSONDecodeError:
            final_value = value

    current[parts[-1]] = final_value


_YAML_STR_TAG = "tag:yaml.org,2002:str"
_YAML_MAP_TAG = "tag:yaml.org,2002:map"
_YAML_NULL_TAG = "tag:yaml.org,2002:null"


def _is_plain_yaml_map(node: Any) -> bool:
    """A ``!!map`` node; ``!!set`` is a mapping node too but loads as a Python set."""
    return isinstance(node, yaml.MappingNode) and node.tag == _YAML_MAP_TAG


def _yaml_inline(value: Any) -> str:
    """Render ``value`` as one line of YAML (flow style for collections).

    The output is ASCII, non-ASCII escaped, so the file reads the same whatever encoding
    ``_load_config()`` decodes it with.
    """
    text = yaml.safe_dump(value, default_flow_style=True, sort_keys=False, width=sys.maxsize)
    # A bare scalar at document level is followed by an explicit document-end marker.
    text = text.rstrip("\n").removesuffix("\n...")
    if "\n" in text:
        raise ValueError("multi-line values cannot be set in place")
    return text


def _yaml_new_keys(parts: list[str], indent: int, value: Any) -> str:
    """Block YAML for a chain of new keys from column ``indent``, the last one set to ``value``."""
    lines = [" " * (indent + 2 * i) + _yaml_inline(part) + ":" for i, part in enumerate(parts)]
    return "\n".join(lines) + " " + _yaml_inline(value)


def _yaml_line_end(raw: str, pos: int) -> int:
    """Offset of the terminator (``\\n`` or ``\\r\\n``) of the line holding ``pos``."""
    end = raw.find("\n", pos)
    if end == -1:
        return len(raw)
    return end - 1 if raw[end - 1 : end] == "\r" else end


def _yaml_content_end(raw: str, node: yaml.Node) -> int:
    """Offset just past ``node``'s own text, before any trailing blank lines or comments.

    PyYAML ends a block collection where the next token starts, which can be several
    comment lines further down, so the end is taken from the collection's last child.
    Backing off trailing whitespace is not right for every block scalar (``|+`` keeps
    its trailing newlines); the caller's re-parse check is what catches that case.
    """
    if isinstance(node, yaml.MappingNode) and not node.flow_style and node.value:
        return _yaml_content_end(raw, node.value[-1][1])
    if isinstance(node, yaml.SequenceNode) and not node.flow_style and node.value:
        return _yaml_content_end(raw, node.value[-1])
    end = int(node.end_mark.index)
    while end > node.start_mark.index and raw[end - 1] in " \t\r\n":
        end -= 1
    return end


def _yaml_has_comment(raw: str, start: int, end: int) -> bool:
    """Whether ``raw[start:end]`` holds a comment, i.e. a ``#`` outside every YAML token."""
    spans: list[tuple[int, int]] = []
    for token in yaml.scan(raw, Loader=yaml.SafeLoader):
        first = token.start_mark.index
        if getattr(token, "style", None) in ("|", ">"):
            # A block scalar's token also covers its header line (`|  # note`), where a
            # `#` starts a comment; its content begins on the next line.
            first = _yaml_line_end(raw, first)
        spans.append((first, token.end_mark.index))
    return any(raw[i] == "#" and not any(a <= i < b for a, b in spans) for i in range(start, end))


def _yaml_block_end(raw: str, node: yaml.Node, indent: int) -> int:
    """End of the text ``node`` owns: its last line, plus the comment lines below it
    that are indented deeper than ``indent`` (blank lines between them included).

    A new sibling is inserted here, so such comments stay above it with the entry
    they describe; a replaced block collection is checked for comments up to here.
    """
    offset = scan = _yaml_line_end(raw, _yaml_content_end(raw, node))
    while scan < len(raw):
        line_start = raw.find("\n", scan) + 1
        if not line_start:
            break
        line_end = _yaml_line_end(raw, line_start)
        body = raw[line_start:line_end].lstrip()
        if body.startswith("#") and line_end - line_start - len(body) > indent:
            offset = scan = line_end
        elif not body:
            scan = line_end
        else:
            break
    return offset


def _set_config_value_in_text(raw: str, key: str, value: str) -> str:
    """Return config text ``raw`` with ``key`` set to ``value``; nothing else is rewritten.

    ``config --set`` used to round-trip the file through ``_load_config()`` and
    ``yaml.safe_dump``. That wrote expanded ``${ENV_VAR}`` secrets back to disk in
    plaintext, dropped every comment, and -- since ``_load_config()`` reads a broken
    file as ``{}`` -- replaced an unparseable config with the one key being set.

    Here the unexpanded text is edited only at the key's own position, and the result
    must re-parse to the old data with exactly this change. What cannot be edited that
    way -- anchors and aliases, a value holding comments, a path through a list --
    raises ValueError (``yaml.YAMLError`` for a file that does not parse), and the
    caller writes nothing.
    """
    data = yaml.safe_load(raw)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("the config is not a YAML mapping")
    # Through an alias the edit would land on the anchor and change every key sharing it.
    if any(getattr(event, "anchor", None) for event in yaml.parse(raw, Loader=yaml.SafeLoader)):
        raise ValueError("the config uses YAML anchors or aliases")

    parts = key.split(".")
    found = yaml.compose(raw, Loader=yaml.SafeLoader)
    depth = 0
    while depth < len(parts) and _is_plain_yaml_map(found):
        matches = [v for k, v in found.value if k.tag == _YAML_STR_TAG and k.value == parts[depth]]
        if not matches:
            break
        found, depth = matches[-1], depth + 1
    where = ".".join(parts[:depth]) or "the top level"
    if depth < len(parts) and found is not None and not _is_plain_yaml_map(found):
        if found.tag == _YAML_NULL_TAG:
            raise ValueError(f"{where} is empty")
        is_list = isinstance(found, yaml.SequenceNode)
        raise ValueError(f"{where} is {'a list' if is_list else 'not a mapping'}")

    expected = copy.deepcopy(data)
    _set_nested_value(expected, key, value)
    new_value = _get_nested_value(expected, key)

    if found is not None and depth == len(parts):
        # The key exists: replace the text of its value.
        start, end = found.start_mark.index, _yaml_content_end(raw, found)
        block = isinstance(found, (yaml.MappingNode, yaml.SequenceNode)) and not found.flow_style
        # Comments on a block collection's last line, or indented under it, would end up
        # beside the new value's last item, so for those the check runs that far.
        check_end = _yaml_block_end(raw, found, int(found.start_mark.column) - 1) if block else end
        if _yaml_has_comment(raw, start, check_end):
            raise ValueError(f"{key} holds comments that the new value would drop or misplace")
        if block and isinstance(new_value, (dict, list)) and new_value:
            # A block collection stays one, aligned where the old one started.
            dumped = yaml.safe_dump(
                new_value, default_flow_style=False, sort_keys=False, width=sys.maxsize
            )
            pad = "\n" + " " * int(found.start_mark.column)
            text = pad.join(dumped.rstrip("\n").split("\n"))
        else:
            text = _yaml_inline(new_value)
        if start and raw[start - 1] not in " \t\r\n":
            text = " " + text  # an empty value starts right after its colon
    elif found is None:
        # Empty or comment-only file: append the keys at the end.
        start = end = len(raw)
        lead = "" if not raw or raw.endswith("\n") else "\n"
        text = lead + _yaml_new_keys(parts, 0, new_value) + "\n"
    else:
        # Insert the missing keys under the deepest existing mapping.
        if found.flow_style:
            raise ValueError(f"{where} is a flow mapping")
        indent = found.value[0][0].start_mark.column
        start = end = _yaml_block_end(raw, found, indent)
        text = "\n" + _yaml_new_keys(parts[depth:], indent, new_value)

    newline = "\r\n" if "\r\n" in raw else "\n" if "\n" in raw else os.linesep
    new_raw = raw[:start] + text.replace("\n", newline) + raw[end:]
    try:
        reparsed = yaml.safe_load(new_raw)
    except yaml.YAMLError as e:
        # The edit produced invalid YAML; the user's file itself is fine.
        raise ValueError("the change could not be made in place") from e
    # Compared as canonical YAML rather than with ==, which ignores key order, equates
    # True with 1, and never equates two separately created NaNs.
    if yaml.safe_dump(reparsed, sort_keys=False) != yaml.safe_dump(expected, sort_keys=False):
        raise ValueError("the change could not be made without altering other values")
    return new_raw


def _write_config_atomically(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` through a sibling temp file, so a failed write
    leaves the old file whole.

    A symlinked config is resolved first so the link survives, and the old file's mode
    carries over (a config holding API keys may be 0600).
    """
    target = path.resolve()
    # A rename would replace a read-only file that a plain write could not open.
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError("the file is read-only")
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if target.exists():
            shutil.copymode(target, tmp)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):  # never let cleanup hide the real error
            os.unlink(tmp)
        raise


def _execution_status(result: Any) -> str:
    status = getattr(result, "execution_status", None)
    if status in ("completed", "degraded", "failed", "cancelled"):
        return str(status)
    return "completed" if getattr(result, "success", False) else "failed"


def _safe_diagnostic(value: Any) -> Any:
    """Redact credential fields and known secret values, not task/output content."""
    credential_name = (
        r"(?:api[_-]?keys?|secrets?|passwords?|credentials?|authorization|cookies?|"
        r"(?:secret[_-]?access|private)[_-]?keys?|"
        r"(?:access|refresh|auth|bearer|id|session)[_-]?tokens?)"
    )
    secret_key = re.compile(
        rf"(?:^|[_-]){credential_name}$|^token$",
        re.IGNORECASE,
    )
    secrets = [
        v
        for k, v in os.environ.items()
        if (secret_key.search(k) or k.upper().endswith("_TOKEN")) and len(v) >= 4
    ]

    def clean(item: Any) -> Any:
        if isinstance(item, dict):
            return {
                key: "[REDACTED]" if secret_key.search(str(key)) else clean(val)
                for key, val in item.items()
            }
        if isinstance(item, (list, tuple)):
            return [clean(val) for val in item]
        if isinstance(item, str):
            for secret in sorted(secrets, key=len, reverse=True):
                item = item.replace(secret, "[REDACTED]")
            item = re.sub(r"(?i)\b(Bearer|Basic)\s+[^\s,;\"']+", r"\1 [REDACTED]", item)
            item = re.sub(
                rf"(?i)((?<![\w-])(?:(?:[\w-]+[_-])?{credential_name}|token)"
                r"\b[\"']?\s*[:=]\s*)"
                r"(?:\"[^\"]*\"|'[^']*'|(?!(?:Bearer|Basic)\b)[^\s,;\"']+)",
                r"\1[REDACTED]",
                item,
            )
            return item
        return item

    return clean(value)


def _prepare_report_result(result: Any) -> Any:
    # Do not revalidate/reclassify engine facts merely by attaching CLI metadata.
    prepared = copy.copy(result)
    for key in (
        "error",
        "validation_errors",
        "provider_errors",
        "degradation_report",
        "health_report",
        "execution_plan",
        "routing_execution_plan",
    ):
        setattr(prepared, key, _safe_diagnostic(getattr(result, key, None)))
    prepared.execution_plan = {
        **(prepared.execution_plan or {}),
        "runtime_identity": runtime_identity(),
    }
    return prepared


def _result_diagnostics(result: Any) -> dict[str, Any]:
    diagnostics = {}
    for key in ("error", "validation_errors", "provider_errors", "degradation_report"):
        value = getattr(result, key, None)
        if value:
            diagnostics[key] = value
    plan = getattr(result, "execution_plan", None) or {}
    for key in (
        "context_preparation",
        "persistence",
        "warnings",
        "degraded_output",
        "provider_auto_fallback",
        "failovers",
        "pending_capabilities",
        "cleanup_incomplete",
    ):
        if plan.get(key):
            diagnostics[key] = plan[key]
    return {key: _safe_diagnostic(value) for key, value in diagnostics.items()}


def _parse_models(models: str | None, providers: list[str]) -> list[str] | None:
    from llm_council.providers.registry import resolve_provider_name

    model_list = [m.strip() for m in models.split(",") if m.strip()] if models else None
    known_providers = {"openai", "openrouter", "vertex-ai", "gemini", "codex", "claude"}
    known_providers.update(resolve_provider_name(p) for p in providers)
    for model in model_list or []:
        prefix, separator, _ = model.partition(":")
        if separator and prefix and resolve_provider_name(prefix) in known_providers:
            raise ValueError(
                "--models accepts positional literal model IDs, not provider:model mappings. "
                "Remove the provider prefix; order models to match --providers "
                "(or pass multiple OpenRouter model IDs for a single OpenRouter provider)."
            )
    return model_list


def _render_result_markdown(
    result: Any,
    *,
    resolved_mode: str | None = None,
    provider_list: list[str] | None = None,
    include_metrics: bool = True,
) -> str:
    """Render a CouncilResult as clean, human-readable Markdown.

    Covers the council output (or validation errors), the adversarial critique,
    and a metrics summary. Used both for stdout rendering and ``--output`` writes
    when ``--format markdown`` is requested.
    """
    lines: list[str] = []
    success = bool(getattr(result, "success", False))
    status = _execution_status(result).upper()
    lines.append(f"# Council Result: {status}")
    lines.append("")

    if success or getattr(result, "output", None) is not None:
        output = getattr(result, "output", None)
        lines.append("## Output")
        lines.append("")
        if output:
            lines.append("```json")
            lines.append(json.dumps(output, indent=2, default=str))
            lines.append("```")
        else:
            lines.append("_No output produced._")
        lines.append("")
    else:
        lines.append("## Errors")
        lines.append("")
        errors = getattr(result, "validation_errors", None) or []
        top_error = getattr(result, "error", None)
        if top_error:
            errors = [top_error, *errors]
        if errors:
            for err in errors:
                lines.append(f"- {_safe_diagnostic(err)}")
        else:
            lines.append("- Unknown error")
        lines.append("")

    degraded = getattr(result, "degraded_output", None)
    if degraded is not None:
        lines.append("## Degraded Output")
        lines.append("")
        lines.append(f"- Source: {getattr(degraded, 'source', None) or 'unknown'}")
        provider = getattr(degraded, "provider", None)
        if provider:
            lines.append(f"- Provider: {provider}")
        reason = getattr(degraded, "reason", None)
        if reason:
            lines.append(f"- Reason: {_safe_diagnostic(reason)}")
        text = getattr(degraded, "text", None)
        if isinstance(text, str) and text.strip():
            lines.append("- Schema-valid: no (raw provider text, not validated output)")
            lines.append("")
            lines.append("```text")
            lines.append(text.strip())
            lines.append("```")
        lines.append("")
    diagnostics = _result_diagnostics(result)
    if diagnostics:
        lines.extend(
            [
                "## Execution Diagnostics",
                "",
                "```json",
                json.dumps(diagnostics, indent=2, default=str),
                "```",
                "",
            ]
        )

    critique = getattr(result, "critique", None)
    if critique:
        lines.append("## Critique")
        lines.append("")
        lines.append(str(critique).strip())
        lines.append("")

    if include_metrics:
        lines.append("## Metrics")
        lines.append("")
        lines.append(f"- Duration: {getattr(result, 'duration_ms', 0)}ms")
        lines.append(f"- Synthesis attempts: {getattr(result, 'synthesis_attempts', 1)}")
        cost_estimate = getattr(result, "cost_estimate", None)
        if cost_estimate is not None:
            cost = getattr(cost_estimate, "estimated_cost_usd", None)
            if cost is not None:
                lines.append(f"- Estimated cost: ${cost:.4f}")
        run_id = getattr(result, "run_id", None)
        if run_id:
            lines.append(f"- Run ID: {run_id}")

        execution_plan = getattr(result, "execution_plan", None) or {}
        plan_mode = execution_plan.get("mode") or resolved_mode
        if plan_mode:
            lines.append(f"- Mode: {plan_mode}")
        plan_providers = execution_plan.get("providers") or provider_list
        if plan_providers:
            lines.append(f"- Providers: {', '.join(plan_providers)}")
        lines.append("")

    routing_decision = getattr(result, "routing_decision", None)
    if getattr(result, "routed", False) and routing_decision:
        lines.append("## Routing")
        lines.append("")
        routing_mode = routing_decision.get("mode")
        mode_suffix = f" --mode {routing_mode}" if isinstance(routing_mode, str) else ""
        lines.append(f"- Routed to: {routing_decision.get('subagent_to_run')}{mode_suffix}")
        lines.append(f"- Router reasoning: {routing_decision.get('reasoning') or 'n/a'}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _validate_output_destination(path: Path) -> None:
    """Probe the destination without changing an existing invocation's result."""
    if path.exists() and not path.is_file():
        raise ValueError(f"Output is not a regular file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}."):
        pass


def _write_result(path: Path, payload: str) -> None:
    """Atomically publish the already-rendered result without changing its format."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            if not payload.endswith("\n"):
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _execute_run(run: Callable[[], Awaitable[CouncilResult]]) -> CouncilResult:
    """Own CLI signals and a finite cleanup window, not library-global handlers."""
    from llm_council.engine.orchestrator import CouncilResult

    loop = asyncio.new_event_loop()
    received_signal = 0
    handlers: dict[int, Callable[[int, FrameType | None], Any] | int | None] = {}
    cancellation_result: CouncilResult | None = None

    async def capture_result() -> CouncilResult:
        nonlocal cancellation_result
        try:
            return await run()
        except asyncio.CancelledError as exc:
            # Python 3.10 can replace CancelledError at a Task boundary.
            cancellation_result = getattr(exc, "result", None)
            raise

    async def supervise() -> CouncilResult:
        nonlocal received_signal
        interrupted: asyncio.Future[int] = loop.create_future()
        active = loop.create_task(capture_result())

        def handle_signal(signum: int, _frame: FrameType | None) -> None:
            nonlocal received_signal
            if received_signal:
                os.write(2, b"Second signal: cleanup incomplete.\n")
                os._exit(128 + signum)
            received_signal = signum
            loop.call_soon_threadsafe(active.cancel)
            loop.call_soon_threadsafe(interrupted.set_result, signum)

        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, handle_signal)
        waiters: tuple[asyncio.Future[Any], ...] = (active, interrupted)
        await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        if not received_signal:
            interrupted.cancel()
            return active.result()

        done, _ = await asyncio.wait({active}, timeout=5.0)
        result = cancellation_result or CouncilResult(
            success=False,
            execution_status="cancelled",
            error="Council run cancelled.",
        )
        if done:
            try:
                active.result()
            except (asyncio.CancelledError, Exception):
                pass
        else:
            result.error = "Council run cancelled; cleanup incomplete after 5 seconds."
        result.execution_status = "cancelled"
        result.success = False
        return result.model_copy(update={"signal_number": received_signal})

    try:
        return loop.run_until_complete(supervise())
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        # Unlike asyncio.run(), do not wait without a deadline a second time.
        for pending in asyncio.all_tasks(loop):
            pending.cancel()
        loop.close()


def _run_contract(command: Callable[..., None]) -> Callable[..., None]:
    """Normalize post-parse failures without replacing Typer's usage errors."""

    @wraps(command)
    def invoke(*args: Any, **kwargs: Any) -> None:
        from llm_council.engine.orchestrator import CouncilResult

        output_file = kwargs.get("output_file")
        output_json = kwargs.get("output_json", False)
        markdown_output = False
        destination_valid = False
        try:
            output_format = (kwargs.get("output_format") or "").strip().lower()
            markdown_output = output_format in {"md", "markdown"}
            if output_format == "json":
                output_json = True
            if output_file:
                _validate_output_destination(output_file)
                destination_valid = True
            if not output_format and not output_json:
                default_format = (
                    (_load_config_defaults().get("output_format") or "").strip().lower()
                )
                output_json = default_format == "json"
                markdown_output = default_format in {"md", "markdown"}
            kwargs["output_json"] = output_json
            command(*args, **kwargs)
        except typer.Exit:
            raise
        except BrokenPipeError:
            # Prevent Python's shutdown flush from changing exit 1 into exit 120.
            try:
                with open(os.devnull, "w") as sink:
                    os.dup2(sink.fileno(), sys.stdout.fileno())
            except (OSError, ValueError):
                pass
            raise typer.Exit(1)
        except Exception as exc:
            result = _prepare_report_result(CouncilResult(success=False, error=str(exc)))
            payload = (
                _render_result_markdown(result)
                if markdown_output
                else json.dumps(result.model_dump(), indent=2, default=str)
            )
            if output_file:
                if destination_valid:
                    try:
                        _write_result(output_file, payload)
                    except OSError as write_error:
                        _get_console(stderr=True).print(
                            f"Error writing result: {_safe_diagnostic(str(write_error))}",
                            markup=False,
                        )
                _get_console(stderr=True).print(f"Error: {result.error}", markup=False)
            elif output_json or markdown_output:
                print(payload, flush=True)
            else:
                _get_console(stderr=True).print(f"Error: {result.error}", markup=False)
            raise typer.Exit(1)

    return invoke


@app.command()
@_run_contract
def run(
    subagent: Annotated[str, typer.Argument(help="Subagent type (drafter, critic, planner, etc.)")],
    task: Annotated[str | None, typer.Argument(help="Task description")] = None,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Agent mode (e.g., impl/arch/test for drafter)"),
    ] = None,
    providers: Annotated[
        str | None,
        typer.Option("--providers", "-p", help="Comma-separated provider list"),
    ] = None,
    models: Annotated[
        str | None,
        typer.Option("--models", "-m", help="Comma-separated model IDs for multi-model council"),
    ] = None,
    no_artifacts: Annotated[
        bool,
        typer.Option("--no-artifacts", help="Disable artifact storage"),
    ] = False,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
    output_format: Annotated[
        str | None,
        typer.Option(
            "--format",
            help="Output format: 'json' or 'markdown' (alias 'md'). "
            "Default preserves the rich/JSON behavior.",
        ),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show detailed output"),
    ] = False,
    timeout: Annotated[
        int | None,
        typer.Option(
            "--timeout", "-t", help="Per-attempt timeout in seconds (10-3600; default 120)"
        ),
    ] = None,
    temperature: Annotated[
        float | None,
        typer.Option("--temperature", help="Model temperature (0.0-2.0)"),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Max output tokens"),
    ] = None,
    runtime_profile: Annotated[
        RuntimeProfile,
        typer.Option(
            "--runtime-profile",
            help="High-level runtime budget override: default or bounded",
        ),
    ] = RuntimeProfile.DEFAULT,
    reasoning_profile: Annotated[
        ReasoningProfile,
        typer.Option(
            "--reasoning-profile",
            help="High-level reasoning override: default, off, or light",
        ),
    ] = ReasoningProfile.DEFAULT,
    input_file: Annotated[
        str | None,
        typer.Option("--input", "-i", help="Read task from file (use '-' for stdin)"),
    ] = None,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write output to file"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would run without executing"),
    ] = False,
    context: Annotated[
        str | None,
        typer.Option("--context", "--system", help="Additional system context/instructions"),
    ] = None,
    files: Annotated[
        list[str] | None,
        typer.Option(
            "--files",
            "-f",
            help=(
                "File paths to include as context (repeatable, or comma-separated). "
                "Once a file is read into the prompt, it replaces the working tree's git "
                "diff as evidence unless --git-diff is given (missing or over-the-limit "
                "files do not); repository-analysis snippets are still added."
            ),
        ),
    ] = None,
    git_diff: Annotated[
        bool | None,
        typer.Option(
            "--git-diff/--no-git-diff",
            help=(
                "Attach the working tree's git diff as review evidence. Default: yes, "
                "unless --files attached a file."
            ),
        ),
    ] = None,
    schema_file: Annotated[
        Path | None,
        typer.Option("--schema", help="Custom output schema JSON file"),
    ] = None,
    route: Annotated[
        bool,
        typer.Option(
            "--route",
            help="When running router, execute the routed subagent and mode after classification",
        ),
    ] = False,
) -> None:
    """Run a council task with the specified subagent."""
    console = _get_console()

    # Handle input from file or stdin. Always UTF-8, never the locale's codepage, and bytes that
    # are not UTF-8 stop the run: a wrong guess reaches every phase of every seat.
    task_text = task
    if input_file:
        try:
            if input_file == "-":
                if isinstance(sys.stdin, io.TextIOWrapper):
                    sys.stdin.reconfigure(encoding="utf-8-sig")
                task_text = sys.stdin.read().strip()
            else:
                input_path = Path(input_file)
                if not input_path.exists():
                    raise ValueError(f"Input file not found: {input_file}")
                task_text = input_path.read_text(encoding="utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            line = exc.object[: exc.start].count(b"\n") + 1
            raise ValueError(
                f"Input is not UTF-8 ({input_file}, line {line}): {exc}. "
                "Save it as UTF-8 and run again."
            ) from exc

    if not task_text:
        raise ValueError("No task provided. Use positional argument or --input")

    # Input validation: limit task size to prevent resource exhaustion
    max_task_length = 100_000  # Character limit, not UTF-8 bytes.
    if len(task_text) > max_task_length:
        raise ValueError(
            f"Task too long ({len(task_text):,} chars). Maximum is {max_task_length:,} characters."
        )

    # Read --files and merge into context
    context_metadata: dict[str, Any] = {}
    if files:
        file_context_parts: list[str] = []
        max_total_bytes = 200_000  # Character caps, not UTF-8 byte caps.
        max_per_file = 50_000
        total_bytes = 0
        file_entries: list[dict[str, Any]] = []
        warnings: list[str] = []
        # Flatten: each entry can be comma-separated or a single path
        all_paths = [p.strip() for entry in files for p in entry.split(",")]
        for fpath in all_paths:
            if not fpath:
                continue
            p = Path(fpath)
            if not p.exists():
                raise ValueError(f"File not found: {fpath}")
            content = p.read_text(encoding="utf-8", errors="replace")
            original_chars = len(content)
            retained_chars = original_chars
            truncated = False
            if len(content) > max_per_file:
                content = content[:max_per_file]
                retained_chars = len(content)
                truncated = True
                warning = f"Truncated {fpath} to {max_per_file} chars."
                warnings.append(warning)
                _warn(f"[yellow]Warning:[/yellow] {warning}")
            if total_bytes + len(content) > max_total_bytes:
                raise ValueError(f"Cannot include {fpath}: 200000 character total limit")
            total_bytes += len(content)
            file_context_parts.append(f"=== FILE: {fpath} ===\n{content}\n=== END: {fpath} ===")
            file_entries.append(
                {
                    "path": fpath,
                    "status": FILE_STATUS_INCLUDED,
                    "original_chars": original_chars,
                    "retained_chars": retained_chars,
                    "truncated": truncated,
                }
            )
        if file_context_parts:
            file_block = "\n\n".join(file_context_parts)
            context = f"{context}\n\n{file_block}" if context else file_block
        context_metadata = {
            "files": file_entries,
            "warnings": warnings,
            "limits": {
                "max_total_chars": max_total_bytes,
                "max_per_file_chars": max_per_file,
            },
            "total_retained_chars": total_bytes,
        }

    # Load defaults from config file
    config_defaults = _load_config_defaults()

    # Resolve the effective output format. Precedence:
    #   1. --format CLI flag (json | markdown/md)
    #   2. --json flag (back-compat shorthand for --format json)
    #   3. config output_format (json | markdown/md | rich)
    # Default preserves the existing rich/JSON behavior.
    _format_aliases = {"json": "json", "markdown": "markdown", "md": "markdown"}
    markdown_output = False
    if output_format is not None:
        normalized_format = _format_aliases.get(output_format.strip().lower())
        if normalized_format is None:
            raise ValueError(
                f"Invalid --format '{output_format}'. Valid values: json, markdown (alias: md)."
            )
        if normalized_format == "json":
            output_json = True
        else:
            markdown_output = True
            output_json = False
    elif output_json:
        # Explicit --json flag already enables JSON output.
        pass
    else:
        config_format = (config_defaults.get("output_format") or "").strip().lower()
        if config_format == "json":
            output_json = True
        elif _format_aliases.get(config_format) == "markdown":
            markdown_output = True

    # Resolve agent aliases
    resolved_agent, resolved_mode, was_deprecated = _resolve_agent_alias(subagent, mode)
    if route and resolved_agent != "router":
        raise ValueError("--route can only be used with the router subagent")

    # Show deprecation warning
    if was_deprecated:
        _warn(
            f"[yellow]Warning:[/yellow] '{subagent}' is deprecated. "
            f"Use '{resolved_agent}' instead. (Will be removed in v1.0)",
        )

    # Build provider list
    if providers:
        provider_list = [p.strip() for p in providers.split(",")]
    else:
        provider_list = _default_providers_for(config_defaults, resolved_agent)

    # Get timeout (CLI > config > default)
    effective_timeout = timeout if timeout is not None else config_defaults.get("timeout", 120)
    if not 10 <= effective_timeout <= 3600:
        raise ValueError("Timeout must be between 10 and 3600 seconds")
    max_retries = config_defaults.get("max_retries", 3)
    enable_degradation = config_defaults.get("enable_degradation", True)

    model_list = _parse_models(models, provider_list)
    # Before the dry run returns, so it never prints a plan the real run would reject.
    check_model_count(provider_list, model_list)

    custom_schema = None
    if schema_file:
        if not schema_file.is_file():
            raise ValueError(f"Schema file not found: {schema_file}")
        custom_schema = json.loads(schema_file.read_text(encoding="utf-8-sig"))

    # Handle dry-run
    if dry_run:
        if output_json or output_file:
            plan = {
                "kind": "plan",
                "execution_status": "not_executed",
                "subagent": resolved_agent,
                "mode": resolved_mode,
                "providers": provider_list,
                "models": model_list,
                "timeout": effective_timeout,
                "context_metadata": context_metadata,
                "runtime_profile": runtime_profile.value,
                "reasoning_profile": reasoning_profile.value,
            }
            if output_file:
                _write_result(output_file, json.dumps(plan, indent=2))
            else:
                print(json.dumps(plan, indent=2), flush=True)
            return
        effective_schema: str = str(schema_file) if schema_file else "default"
        if not schema_file:
            try:
                from llm_council.subagents import get_effective_schema, load_subagent

                effective_schema = (
                    get_effective_schema(load_subagent(resolved_agent), resolved_mode) or "default"
                )
            except Exception:
                effective_schema = "default"

        _print(f"[bold]Dry run:[/bold] would execute {resolved_agent}")
        _print(f"  Mode: {resolved_mode or 'default'}")
        _print(f"  Providers: {', '.join(provider_list)}")
        _print(f"  Models: {', '.join(model_list) if model_list else 'default'}")
        _print(f"  Timeout: {effective_timeout}s")
        _print(f"  Temperature: {temperature if temperature is not None else 'default'}")
        _print(f"  Max tokens: {max_tokens if max_tokens is not None else 'default'}")
        _print(f"  Runtime profile: {runtime_profile.value}")
        _print(f"  Reasoning profile: {reasoning_profile.value}")
        ctx_display = context[:50] + "..." if context and len(context) > 50 else context or "none"
        _print(f"  Context: {ctx_display}")
        _print(f"  Schema: {effective_schema}")
        _print(f"  Follow router: {'yes' if route else 'no'}")
        _print(f"  Task: {task_text[:100]}{'...' if len(task_text) > 100 else ''}")
        return

    if not output_json and not output_file:
        mode_str = f" --mode {resolved_mode}" if resolved_mode else ""
        if model_list and len(model_list) > 1:
            _print(
                f"[bold blue]Council[/bold blue] Running {resolved_agent}{mode_str} with "
                f"{len(model_list)} models..."
            )
        else:
            _print(
                f"[bold blue]Council[/bold blue] Running {resolved_agent}{mode_str} with "
                f"{len(provider_list)} provider(s)..."
            )

    try:
        from llm_council import Council
        from llm_council.protocol.types import CouncilConfig

        config = CouncilConfig(
            providers=provider_list,
            models=model_list,
            timeout=effective_timeout,
            max_retries=max_retries,
            enable_artifact_store=not no_artifacts,
            enable_health_check=False,
            enable_graceful_degradation=enable_degradation,
            mode=resolved_mode,
            temperature=temperature,
            max_tokens=max_tokens,
            runtime_profile=runtime_profile,
            reasoning_profile=reasoning_profile,
            system_context=context,
            context_metadata=context_metadata,
            git_diff_evidence=git_diff,
            output_schema=custom_schema,
            follow_router=route,
            provider_configs=_load_provider_configs(),
            provider_budgets=_load_provider_budgets(),
            fallback_providers=_load_fallback_providers(),
            providers_by_subagent={} if providers else _providers_by_subagent(config_defaults),
        )

        council = Council(config=config)
        result = _execute_run(
            lambda: council.run(task=task_text, subagent=resolved_agent, follow_router=route)
        )
        result = _prepare_report_result(result)

        if markdown_output:
            output_payload = _render_result_markdown(
                result,
                resolved_mode=resolved_mode,
                provider_list=provider_list,
            )
        else:
            output_payload = json.dumps(result.model_dump(), indent=2, default=str)

        # Write to file or stdout
        if output_file:
            _write_result(output_file, output_payload)
        elif markdown_output:
            print(output_payload, end="" if output_payload.endswith("\n") else "\n")
        elif output_json:
            print(output_payload, flush=True)
        else:
            status = _execution_status(result)
            style = (
                "green" if status == "completed" else "yellow" if status == "degraded" else "red"
            )
            body = (
                json.dumps(result.output, indent=2)
                if result.success or result.output is not None
                else "\n".join(result.validation_errors or [result.error or "Unknown error"])
            )
            console.print(
                Panel(Text(body), title=f"Council Result: {status.upper()}", border_style=style)
            )
            diagnostics = _result_diagnostics(result)
            if diagnostics:
                console.print("Execution Diagnostics:")
                console.print(json.dumps(diagnostics, indent=2, default=str), markup=False)

            degraded = result.degraded_output
            if degraded is not None:
                detail = [f"Source: {degraded.source}"]
                if degraded.provider:
                    detail.append(f"Provider: {degraded.provider}")
                if degraded.reason:
                    detail.append(f"Reason: {_safe_diagnostic(degraded.reason)}")
                text = degraded.text
                if isinstance(text, str) and text.strip():
                    preview = text.strip()
                    if len(preview) > 2000:
                        preview = preview[:2000] + "\n... (truncated; full text in --json output)"
                    detail.append("Schema-valid: no (raw provider text)")
                    detail.append("")
                    detail.append(preview)
                console.print(
                    Panel(
                        "\n".join(detail),
                        title="[yellow]Degraded Fallback[/yellow]",
                        border_style="yellow",
                    )
                )

            if verbose:
                console.print("\n[bold]Metrics:[/bold]")
                console.print(f"  Duration: {result.duration_ms}ms")
                console.print(f"  Attempts: {result.synthesis_attempts}")
                if result.cost_estimate:
                    console.print(f"  Est. cost: ${result.cost_estimate.estimated_cost_usd:.4f}")
                if result.execution_plan:
                    console.print("\n[bold]Execution Plan:[/bold]")
                    console.print(
                        f"  Mode: {result.execution_plan.get('mode') or resolved_mode or 'default'}"
                    )
                    console.print(
                        f"  Schema: {result.execution_plan.get('schema_name') or 'none'} "
                        f"({result.execution_plan.get('schema_source') or 'unknown'})"
                    )
                    console.print(
                        f"  Model pack: {result.execution_plan.get('model_pack') or 'default'} "
                        f"({result.execution_plan.get('model_pack_source') or 'unknown'})"
                    )
                    console.print(
                        "  Execution profile: "
                        f"{result.execution_plan.get('execution_profile') or 'prompt_only'}"
                    )
                    console.print(
                        "  Runtime profile: "
                        f"{result.execution_plan.get('runtime_profile') or 'default'}"
                    )
                    console.print(
                        f"  Budget class: {result.execution_plan.get('budget_class') or 'normal'}"
                    )
                    providers_display = result.execution_plan.get("providers") or provider_list
                    console.print(f"  Providers: {', '.join(providers_display)}")
                    required_capabilities = result.execution_plan.get("required_capabilities") or []
                    if required_capabilities:
                        console.print(
                            "  Required capabilities: " + ", ".join(required_capabilities)
                        )
                    registered_tools = result.execution_plan.get("registered_tools") or []
                    if registered_tools:
                        console.print("  Registered tools: " + ", ".join(registered_tools))
                    evidence_items = result.execution_plan.get("evidence_items")
                    if evidence_items:
                        console.print(f"  Evidence items: {evidence_items}")
                    executed_capabilities = result.execution_plan.get("executed_capabilities") or []
                    if executed_capabilities:
                        console.print(
                            "  Executed capabilities: " + ", ".join(executed_capabilities)
                        )
                    pending_capabilities = result.execution_plan.get("pending_capabilities") or []
                    if pending_capabilities:
                        console.print("  Pending capabilities: " + ", ".join(pending_capabilities))
                    model_overrides = result.execution_plan.get("model_overrides") or {}
                    if model_overrides:
                        console.print(
                            "  Model overrides: "
                            + ", ".join(
                                f"{provider}={model}"
                                for provider, model in sorted(model_overrides.items())
                            )
                        )
                    reasoning = result.execution_plan.get("reasoning")
                    reasoning_profile_used = result.execution_plan.get("reasoning_profile")
                    if reasoning_profile_used:
                        console.print(f"  Reasoning profile: {reasoning_profile_used}")
                    phase_token_budgets = result.execution_plan.get("phase_token_budgets") or {}
                    if phase_token_budgets:
                        console.print(
                            "  Phase token budgets: "
                            + ", ".join(
                                f"{phase}={tokens}" for phase, tokens in phase_token_budgets.items()
                            )
                        )
                    if reasoning:
                        console.print(
                            "  Reasoning: "
                            + ", ".join(
                                f"{key}={value}"
                                for key, value in reasoning.items()
                                if value is not None
                            )
                        )
                    preflight = result.execution_plan.get("preflight_estimate") or {}
                    if preflight:
                        console.print(
                            "  Preflight strategy: "
                            f"{preflight.get('request_strategy', 'single_run')}"
                        )
                    context_prep = result.execution_plan.get("context_preparation") or {}
                    if context_prep.get("warnings"):
                        console.print("  Context warnings:")
                        for warning in context_prep["warnings"]:
                            console.print(f"    - {warning}")
                    if result.execution_plan.get("warnings"):
                        console.print("  Runtime warnings:")
                        for warning in result.execution_plan["warnings"]:
                            console.print(f"    - {warning}")
                if result.routed and result.routing_decision:
                    routing_mode = result.routing_decision.get("mode")
                    routing_mode_suffix = (
                        f" --mode {routing_mode}" if isinstance(routing_mode, str) else ""
                    )
                    console.print("\n[bold]Routing:[/bold]")
                    console.print(
                        "  Routed to: "
                        f"{result.routing_decision.get('subagent_to_run')}"
                        f"{routing_mode_suffix}"
                    )
                    console.print(
                        f"  Router reasoning: {result.routing_decision.get('reasoning') or 'n/a'}"
                    )

        sys.stdout.flush()
        sys.stderr.flush()
        if not result.success:
            signum = getattr(result, "signal_number", None)
            raise typer.Exit(128 + signum if isinstance(signum, int) else 1)
    except Exception:
        raise


@app.command()
def doctor(
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
    provider_filters: Annotated[
        list[str] | None,
        typer.Option("--provider", help="Check one or more specific providers"),
    ] = None,
    deep: Annotated[
        bool,
        typer.Option(
            "--deep",
            help=(
                "Run a low-cost non-interactive generation probe after the normal provider health "
                "check. This may incur API/CLI usage."
            ),
        ),
    ] = False,
    probe_timeout: Annotated[
        float,
        typer.Option(
            "--probe-timeout",
            min=1.0,
            help="Timeout in seconds for the deep readiness probe",
        ),
    ] = 5.0,
) -> None:
    """Check provider availability and configuration."""
    console = _get_console()

    # Apply output_format default from config (CLI flag takes precedence)
    if not output_json:
        config_defaults = _load_config_defaults()
        output_json = config_defaults.get("output_format") == "json"

    if not output_json:
        _print("[bold blue]Council Doctor[/bold blue] Checking providers...\n")

    from llm_council.providers.registry import get_registry

    registry = get_registry()
    provider_names = registry.list_providers()

    if provider_filters:
        requested = [
            item.strip() for raw in provider_filters for item in raw.split(",") if item.strip()
        ]
        selected: list[str] = []
        for requested_name in requested:
            normalized = registry.resolve_name(requested_name)
            if normalized not in provider_names:
                if output_json:
                    print(
                        json.dumps(
                            {
                                "error": f"Unknown provider: {requested_name}",
                                "available": provider_names,
                            }
                        )
                    )
                else:
                    console.print(f"[red]Error:[/red] Unknown provider: {requested_name}")
                    console.print(f"Available: {', '.join(provider_names)}")
                raise typer.Exit(1)
            if normalized not in selected:
                selected.append(normalized)
        provider_names = selected

    if not provider_names:
        if output_json:
            print(json.dumps({"providers": [], "error": "No providers registered"}))
        else:
            console.print("[yellow]No providers registered.[/yellow]")
            console.print("Install provider packages: pip install the-llm-council[all]")
        return

    # Load per-provider config so doctor shows configured models
    provider_cfgs = _load_provider_configs()

    def _extract_http_error_message(error: httpx.HTTPStatusError) -> str:
        """Extract a provider-supplied error message when available."""

        try:
            payload = error.response.json()
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            nested_error = payload.get("error")
            if isinstance(nested_error, dict):
                message = nested_error.get("message")
                if isinstance(message, str) and message.strip():
                    return message.strip()
            message = payload.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()

        text = error.response.text.strip()
        if text:
            return text
        return str(error)

    def _format_probe_failure(name: str, provider: Any, error: Exception) -> str:
        """Render deep-probe failures with provider-specific guidance when possible."""

        if isinstance(error, httpx.HTTPStatusError):
            status_code = error.response.status_code
            upstream_message = _extract_http_error_message(error)
            configured_model = getattr(provider, "_default_model", None)
            lowered_message = upstream_message.lower()
            if (
                name == "openrouter"
                and status_code == 404
                and isinstance(configured_model, str)
                and configured_model.strip()
                and (
                    "deprecated" in lowered_message
                    or "deprecation" in lowered_message
                    or ("transition" in lowered_message and "access" in lowered_message)
                )
            ):
                return (
                    f"OpenRouter probe failed for configured model '{configured_model}': "
                    f"{upstream_message} Update providers.openrouter.default_model or use --models."
                )
            generic_message = str(error)
            if upstream_message and upstream_message not in generic_message:
                return f"{generic_message} - {upstream_message}"
        return str(error)

    async def _run_deep_probe(name: str, provider: Any) -> dict[str, Any]:
        from time import perf_counter

        from llm_council.providers.base import (
            GenerateRequest,
            GenerateResponse,
            ensure_text_response,
        )

        start = perf_counter()
        async with provider_call_slot(name, timeout_seconds=max(float(probe_timeout), 1.0)):
            response = await provider.generate(
                GenerateRequest(
                    prompt="Reply with OK and nothing else.",
                    timeout_seconds=probe_timeout,
                )
            )
        latency_ms = round((perf_counter() - start) * 1000, 1)
        if not isinstance(response, GenerateResponse):
            raise TypeError("Deep probe requires a non-streaming GenerateResponse.")
        ensure_text_response(response, provider=name, phase="probe")
        text = (response.text or "").strip()
        return {
            "probe_ok": True,
            "probe_message": text[:120],
            "probe_latency_ms": latency_ms,
        }

    async def _check_provider(name: str) -> dict[str, Any]:
        try:
            kwargs = provider_cfgs.get(name, {})
            provider = registry.get_provider(name, **kwargs)
            result = await provider.doctor()
            payload = {
                "name": name,
                "ok": result.ok,
                "message": result.message or "",
                "latency_ms": result.latency_ms,
            }
            details = dict(result.details or {})
            if details:
                payload["details"] = details
            if deep:
                if result.ok:
                    try:
                        payload.update(await _run_deep_probe(name, provider))
                    except Exception as e:
                        payload.update(
                            {
                                "probe_ok": False,
                                "probe_message": _format_probe_failure(name, provider, e),
                                "probe_latency_ms": None,
                            }
                        )
                else:
                    payload.update(
                        {
                            "probe_ok": False,
                            "probe_message": "Skipped because base doctor failed",
                            "probe_latency_ms": None,
                        }
                    )
            return payload
        except Exception as e:
            payload = {
                "name": name,
                "ok": False,
                "message": str(e),
                "latency_ms": None,
            }
            if deep:
                payload.update(
                    {
                        "probe_ok": False,
                        "probe_message": "Skipped because provider initialization failed",
                        "probe_latency_ms": None,
                    }
                )
            return payload

    async def _run_all_checks() -> list[dict[str, Any]]:
        if deep:
            results: list[dict[str, Any]] = []
            for name in provider_names:
                results.append(await _check_provider(name))
            return results
        return await asyncio.gather(*[_check_provider(n) for n in provider_names])

    results = asyncio.run(_run_all_checks())

    if output_json:
        print(json.dumps({"providers": results}, indent=2))
    else:
        table = Table(title="Provider Status")
        table.add_column("Provider", style="cyan")
        table.add_column("Status")
        table.add_column("Message")
        table.add_column("Latency")
        if deep:
            table.add_column("Probe")
            table.add_column("Probe Latency")

        for r in results:
            status = "[green]OK[/green]" if r["ok"] else "[red]FAIL[/red]"
            latency = f"{r['latency_ms']:.0f}ms" if r["latency_ms"] else "-"
            row = [r["name"], status, r["message"] or "-", latency]
            if deep:
                probe_status = "[green]OK[/green]" if r.get("probe_ok") else "[red]FAIL[/red]"
                probe_latency = (
                    f"{r['probe_latency_ms']:.0f}ms" if r.get("probe_latency_ms") else "-"
                )
                row.extend([f"{probe_status} {r.get('probe_message') or '-'}", probe_latency])
            table.add_row(*row)

        console.print(table)


@app.command("eval")
def evaluate(
    dataset_path: Annotated[
        Path,
        typer.Argument(help="Path to an evaluation dataset (.yaml, .yml, or .json)"),
    ],
    providers: Annotated[
        str | None,
        typer.Option("--providers", "-p", help="Comma-separated provider list"),
    ] = None,
    models: Annotated[
        str | None,
        typer.Option("--models", "-m", help="Comma-separated model IDs for multi-model council"),
    ] = None,
    timeout: Annotated[
        int | None,
        typer.Option("--timeout", help="Override per-provider timeout in seconds"),
    ] = None,
    max_retries: Annotated[
        int | None,
        typer.Option("--max-retries", help="Override synthesis retry count"),
    ] = None,
    runtime_profile: Annotated[
        RuntimeProfile,
        typer.Option(
            "--runtime-profile",
            help="High-level runtime budget override for eval runs: default or bounded",
        ),
    ] = RuntimeProfile.DEFAULT,
    reasoning_profile: Annotated[
        ReasoningProfile,
        typer.Option(
            "--reasoning-profile",
            help="High-level reasoning override for eval runs: default, off, or light",
        ),
    ] = ReasoningProfile.DEFAULT,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write report to file"),
    ] = None,
    case_ids: Annotated[
        list[str] | None,
        typer.Option("--case", help="Restrict eval to one or more case IDs"),
    ] = None,
    max_cases: Annotated[
        int | None,
        typer.Option("--max-cases", help="Run only the first N selected cases"),
    ] = None,
    fail_fast: Annotated[
        bool,
        typer.Option("--fail-fast", help="Stop on the first failing case"),
    ] = False,
) -> None:
    """Run a dataset-driven evaluation and emit per-mode scorecards."""
    console = _get_console()

    # Apply output_format default from config (CLI flag takes precedence)
    if not output_json:
        config_defaults = _load_config_defaults()
        output_json = config_defaults.get("output_format") == "json"
    else:
        config_defaults = _load_config_defaults()

    if providers:
        provider_list = [p.strip() for p in providers.split(",") if p.strip()]
    else:
        provider_list = config_defaults.get("providers", ["openrouter"])

    try:
        dataset = load_eval_dataset(dataset_path)
        base_config = _build_eval_base_config(
            provider_list,
            models,
            config_defaults,
            timeout_override=timeout,
            max_retries_override=max_retries,
            runtime_profile=runtime_profile,
            reasoning_profile=reasoning_profile,
            providers_by_subagent={} if providers else _providers_by_subagent(config_defaults),
        )
        report = asyncio.run(
            run_eval_dataset(
                dataset,
                base_config=base_config,
                case_ids=case_ids,
                max_cases=max_cases,
                fail_fast=fail_fast,
            )
        )
    except Exception as e:
        if output_json:
            print(json.dumps({"error": str(e)}))
        else:
            console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    _emit_eval_report(report, output_json=output_json, output_file=output_file)
    if report.failed_cases:
        raise typer.Exit(1)


@app.command("eval-compare")
def evaluate_compare(
    dataset_path: Annotated[
        Path,
        typer.Argument(help="Path to an evaluation dataset (.yaml, .yml, or .json)"),
    ],
    variants_path: Annotated[
        Path,
        typer.Argument(help="Path to a named variant file (.yaml, .yml, or .json)"),
    ],
    providers: Annotated[
        str | None,
        typer.Option("--providers", "-p", help="Base comma-separated provider list"),
    ] = None,
    models: Annotated[
        str | None,
        typer.Option("--models", "-m", help="Base comma-separated model IDs"),
    ] = None,
    timeout: Annotated[
        int | None,
        typer.Option("--timeout", help="Override per-provider timeout in seconds"),
    ] = None,
    max_retries: Annotated[
        int | None,
        typer.Option("--max-retries", help="Override synthesis retry count"),
    ] = None,
    runtime_profile: Annotated[
        RuntimeProfile,
        typer.Option(
            "--runtime-profile",
            help="High-level runtime budget override for compare runs: default or bounded",
        ),
    ] = RuntimeProfile.DEFAULT,
    reasoning_profile: Annotated[
        ReasoningProfile,
        typer.Option(
            "--reasoning-profile",
            help="High-level reasoning override for compare runs: default, off, or light",
        ),
    ] = ReasoningProfile.DEFAULT,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write report to file"),
    ] = None,
    variant_names: Annotated[
        list[str] | None,
        typer.Option("--variant", help="Restrict compare to one or more named variants"),
    ] = None,
    case_ids: Annotated[
        list[str] | None,
        typer.Option("--case", help="Restrict eval to one or more case IDs"),
    ] = None,
    max_cases: Annotated[
        int | None,
        typer.Option("--max-cases", help="Run only the first N selected cases"),
    ] = None,
    fail_fast: Annotated[
        bool,
        typer.Option("--fail-fast", help="Stop on the first failing case"),
    ] = False,
) -> None:
    """Compare multiple named runtime variants on the same evaluation dataset."""
    console = _get_console()

    if not output_json:
        config_defaults = _load_config_defaults()
        output_json = config_defaults.get("output_format") == "json"
    else:
        config_defaults = _load_config_defaults()

    if providers:
        provider_list = [p.strip() for p in providers.split(",") if p.strip()]
    else:
        provider_list = config_defaults.get("providers", ["openrouter"])

    try:
        dataset = load_eval_dataset(dataset_path)
        variants = load_eval_variants(variants_path)
        base_config = _build_eval_base_config(
            provider_list,
            models,
            config_defaults,
            timeout_override=timeout,
            max_retries_override=max_retries,
            runtime_profile=runtime_profile,
            reasoning_profile=reasoning_profile,
            providers_by_subagent={} if providers else _providers_by_subagent(config_defaults),
            # A variant may replace the providers; each merged variant is checked instead.
            defer_model_check=True,
        )
        report = asyncio.run(
            run_eval_comparison(
                dataset,
                variants,
                base_config=base_config,
                variant_names=variant_names,
                case_ids=case_ids,
                max_cases=max_cases,
                fail_fast=fail_fast,
            )
        )
    except Exception as e:
        if output_json:
            print(json.dumps({"error": str(e)}))
        else:
            console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    _emit_eval_comparison_report(report, output_json=output_json, output_file=output_file)
    if any(item.report.failed_cases for item in report.variant_results):
        raise typer.Exit(1)


def _build_eval_base_config(
    provider_list: list[str],
    models: str | None,
    config_defaults: dict[str, Any],
    *,
    timeout_override: int | None = None,
    max_retries_override: int | None = None,
    runtime_profile: RuntimeProfile = RuntimeProfile.DEFAULT,
    reasoning_profile: ReasoningProfile = ReasoningProfile.DEFAULT,
    providers_by_subagent: dict[str, list[str]] | None = None,
    defer_model_check: bool = False,
) -> CouncilConfig:
    """Build the shared CouncilConfig used by eval commands.

    ``defer_model_check`` leaves the model pairing to ``_merge_variant_config``, for
    eval-compare, where a variant may replace the providers the models pair with.
    """

    from llm_council.protocol.types import CouncilConfig

    model_list = _parse_models(models, provider_list)
    effective_timeout = (
        timeout_override if timeout_override is not None else config_defaults.get("timeout", 120)
    )
    max_retries = (
        max_retries_override
        if max_retries_override is not None
        else config_defaults.get("max_retries", 3)
    )
    enable_degradation = config_defaults.get("enable_degradation", True)

    config = CouncilConfig(
        providers=provider_list,
        models=None if defer_model_check else model_list,
        timeout=effective_timeout,
        max_retries=max_retries,
        enable_artifact_store=True,
        enable_health_check=False,
        enable_graceful_degradation=enable_degradation,
        runtime_profile=runtime_profile,
        reasoning_profile=reasoning_profile,
        provider_configs=_load_provider_configs(),
        provider_budgets=_load_provider_budgets(),
        fallback_providers=_load_fallback_providers(),
        providers_by_subagent=providers_by_subagent or {},
    )
    if defer_model_check:
        return config.model_copy(update={"models": model_list})
    return config


def _emit_eval_report(
    report: EvalReport,
    *,
    output_json: bool,
    output_file: Path | None,
) -> None:
    """Render an evaluation report to stdout and optionally to a file."""

    console = _get_console()
    payload = report.model_dump()

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        if output_json:
            output_file.write_text(json.dumps(payload, indent=2, default=str))
        else:
            output_file.write_text(json.dumps(payload, indent=2, default=str))

    if output_json:
        print(json.dumps(payload, indent=2, default=str))
        return

    summary = (
        f"Cases: {report.passed_cases}/{report.total_cases} passed\n"
        f"Criteria: {report.passed_criteria}/{report.total_criteria} passed\n"
        f"Duration: {report.duration_ms}ms"
    )
    title = f"[green]Eval: {report.dataset_name}[/green]"
    border_style = "green" if report.failed_cases == 0 else "yellow"
    console.print(Panel(summary, title=title, border_style=border_style))

    table = Table(title="Per-Mode Scorecards")
    table.add_column("Mode", style="cyan")
    table.add_column("Cases")
    table.add_column("Case Pass Rate")
    table.add_column("Criteria Pass Rate")
    table.add_column("Avg Duration")

    for item in report.mode_scorecards:
        table.add_row(
            item.mode_key,
            f"{item.passed_cases}/{item.total_cases}",
            f"{item.case_pass_rate:.0%}",
            f"{item.criteria_pass_rate:.0%}",
            f"{item.average_duration_ms}ms",
        )
    console.print(table)

    failing_cases = [case for case in report.case_results if not case.passed]
    if failing_cases:
        console.print("\n[bold]Failing Cases:[/bold]")
        for case in failing_cases:
            failures = [criterion for criterion in case.criteria if not criterion.passed]
            failure_summary = "; ".join(
                "{}: {}".format(
                    criterion.name,
                    criterion.message
                    or f"expected {criterion.expected!r}, got {criterion.actual!r}",
                )
                for criterion in failures
            )
            console.print(f"  - {case.case_id} ({case.mode_key}): {failure_summary}")


def _emit_eval_comparison_report(
    report: EvalComparisonReport,
    *,
    output_json: bool,
    output_file: Path | None,
) -> None:
    """Render a comparison report across named runtime variants."""

    console = _get_console()
    payload = report.model_dump()

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(payload, indent=2, default=str))

    if output_json:
        print(json.dumps(payload, indent=2, default=str))
        return

    summary = (
        f"Dataset: {report.dataset_name}\n"
        f"Variants: {len(report.variant_results)}\n"
        f"Best: {report.best_variant or '-'}"
    )
    console.print(
        Panel(
            summary,
            title="[green]Eval Comparison[/green]",
            border_style="green" if report.variant_results else "yellow",
        )
    )

    table = Table(title="Variant Ranking")
    table.add_column("Rank")
    table.add_column("Variant", style="cyan")
    table.add_column("Cases")
    table.add_column("Case Pass Rate")
    table.add_column("Criteria Pass Rate")
    table.add_column("Duration")
    table.add_column("Providers")

    results_by_name = {item.variant_name: item for item in report.variant_results}
    for index, variant_name in enumerate(report.ranking, start=1):
        item = results_by_name[variant_name]
        variant_report = item.report
        table.add_row(
            str(index),
            variant_name,
            f"{variant_report.passed_cases}/{variant_report.total_cases}",
            f"{variant_report.case_pass_rate:.0%}",
            f"{variant_report.criteria_pass_rate:.0%}",
            f"{variant_report.duration_ms}ms",
            ", ".join(item.providers),
        )
    console.print(table)


@app.command()
def eval_import_pr(
    repo: Annotated[
        str,
        typer.Argument(help="GitHub repo slug, e.g. sherifkozman/eve"),
    ],
    pr_number: Annotated[
        int,
        typer.Argument(help="Pull request number to import"),
    ],
    output_root: Annotated[
        Path | None,
        typer.Option(
            "--output-root",
            help="Local-only output root. Defaults to .council-private/imports/github",
        ),
    ] = None,
    max_diff_lines: Annotated[
        int | None,
        typer.Option("--max-diff-lines", help="Optionally truncate imported patch to N lines"),
    ] = None,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
) -> None:
    """Import a PR diff and Greptile review labels into local-only storage."""
    console = _get_console()

    try:
        imported = import_github_pr_review(
            repo,
            pr_number,
            output_root=output_root,
            max_diff_lines=max_diff_lines,
        )
    except Exception as e:
        if output_json:
            print(json.dumps({"error": str(e)}))
        else:
            console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    payload = imported.model_dump()
    if output_json:
        print(json.dumps(payload, indent=2, default=str))
        return

    console.print(
        Panel(
            "\n".join(
                [
                    f"Repo: {imported.repo}",
                    f"PR: {imported.pr_number}",
                    f"Title: {imported.title}",
                    f"Imported Greptile comments: {imported.imported_comment_count}",
                    f"Import root: {imported.import_root}",
                    f"Review input: {imported.review_input_path}",
                    f"Labels: {imported.greptile_labels_path}",
                ]
            ),
            title="[green]PR Import Complete[/green]",
            border_style="green",
        )
    )


@storage_app.command("status")
def storage_status(
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
) -> None:
    """Show active, default, and legacy council storage locations."""
    console = _get_console()
    paths = ArtifactStore.inspect_storage_paths()
    payload = {
        "active_artifact_dir": str(paths.active_artifact_dir),
        "active_db_path": str(paths.active_db_path),
        "default_artifact_dir": str(paths.default_artifact_dir),
        "default_db_path": str(paths.default_db_path),
        "legacy_artifact_dir": str(paths.legacy_artifact_dir),
        "legacy_db_path": str(paths.legacy_db_path),
        "using_legacy": paths.using_legacy,
        "legacy_exists": paths.legacy_artifact_dir.exists() or paths.legacy_db_path.exists(),
        "default_exists": paths.default_artifact_dir.exists() or paths.default_db_path.exists(),
    }

    if output_json:
        print(json.dumps(payload, indent=2))
        return

    table = Table(title="Council Storage")
    table.add_column("Setting")
    table.add_column("Value")
    table.add_row("Active artifacts", str(paths.active_artifact_dir))
    table.add_row("Active ledger", str(paths.active_db_path))
    table.add_row("Default neutral artifacts", str(paths.default_artifact_dir))
    table.add_row("Default neutral ledger", str(paths.default_db_path))
    table.add_row("Legacy artifacts", str(paths.legacy_artifact_dir))
    table.add_row("Legacy ledger", str(paths.legacy_db_path))
    table.add_row("Using legacy store", "yes" if paths.using_legacy else "no")
    console.print(table)
    if paths.using_legacy:
        console.print(
            "[yellow]Legacy ~/.claude council storage is active. "
            "Run `council storage migrate` to copy it into ~/.council.[/yellow]"
        )


@storage_app.command("migrate")
def storage_migrate(
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would be copied without changing files"),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite the neutral target if it already exists"),
    ] = False,
    output_json: Annotated[
        bool,
        typer.Option("--json", help="Output as JSON"),
    ] = False,
) -> None:
    """Copy legacy ~/.claude council storage into the neutral ~/.council home."""
    console = _get_console()

    try:
        result = ArtifactStore.migrate_legacy_storage(dry_run=dry_run, force=force)
    except Exception as e:
        if output_json:
            print(json.dumps({"error": str(e)}))
        else:
            console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    payload = {
        "source_artifact_dir": str(result.source_artifact_dir),
        "source_db_path": str(result.source_db_path),
        "target_artifact_dir": str(result.target_artifact_dir),
        "target_db_path": str(result.target_db_path),
        "dry_run": result.dry_run,
        "migrated": result.migrated,
        "copied_files": result.copied_files,
        "copied_db": result.copied_db,
        "message": result.message,
    }

    if output_json:
        print(json.dumps(payload, indent=2))
        return

    border_style = "green" if result.migrated else "yellow"
    console.print(
        Panel(
            "\n".join(
                [
                    result.message,
                    f"Source artifacts: {result.source_artifact_dir}",
                    f"Source ledger: {result.source_db_path}",
                    f"Target artifacts: {result.target_artifact_dir}",
                    f"Target ledger: {result.target_db_path}",
                    f"Artifact files copied: {result.copied_files}",
                    f"Ledger copied: {'yes' if result.copied_db else 'no'}",
                    "Source data was left untouched.",
                ]
            ),
            title="[green]Council Storage Migration[/green]"
            if result.migrated
            else "[yellow]Council Storage Migration[/yellow]",
            border_style=border_style,
        )
    )


@app.command()
def config(
    show: Annotated[
        bool,
        typer.Option("--show", help="Show current configuration"),
    ] = False,
    init: Annotated[
        bool,
        typer.Option("--init", help="Initialize default configuration"),
    ] = False,
    path: Annotated[
        bool,
        typer.Option("--path", help="Show config file path"),
    ] = False,
    validate: Annotated[
        bool,
        typer.Option("--validate", help="Validate configuration file"),
    ] = False,
    get_key: Annotated[
        str | None,
        typer.Option("--get", help="Get config value by key (dot notation)"),
    ] = None,
    set_key: Annotated[
        str | None,
        typer.Option("--set", help="Set config key (use with value argument)"),
    ] = None,
    set_value: Annotated[
        str | None,
        typer.Argument(help="Value to set (when using --set)"),
    ] = None,
    edit: Annotated[
        bool,
        typer.Option("--edit", help="Open config in $EDITOR"),
    ] = False,
) -> None:
    """Manage LLM Council configuration."""
    console = _get_console()
    config_file = _get_config_file()
    config_dir = config_file.parent

    # --path: Show config file path
    if path:
        print(str(config_file))
        return

    # --show: Show current configuration
    if show:
        if config_file.exists():
            console.print(_read_config_text(config_file))
        else:
            console.print("[yellow]No configuration file found.[/yellow]")
            console.print(f"Run 'council config --init' to create one at {config_file}")
        return

    # --init: Initialize default configuration
    if init:
        config_dir.mkdir(parents=True, exist_ok=True)
        default_config = """\
# LLM Council Configuration

# Provider configurations (API keys, models, etc.)
providers:
  - name: openrouter
    api_key: ${OPENROUTER_API_KEY}
    default_model: anthropic/claude-opus-5.5

# Default settings for 'council run' command
defaults:
  # Providers to use when --providers flag is not specified
  providers:
    - openrouter
  timeout: 120
  max_retries: 3
"""
        config_file.write_text(default_config)
        console.print(f"[green]Created configuration at {config_file}[/green]")
        return

    # --validate: Validate configuration
    if validate:
        if not config_file.exists():
            console.print("[red]Error:[/red] No configuration file found")
            raise typer.Exit(1)

        try:
            config_data = yaml.safe_load(_read_config_text(config_file))
            if not isinstance(config_data, dict):
                console.print("[red]Error:[/red] Configuration must be a YAML dictionary")
                raise typer.Exit(1)

            # Basic validation
            if "providers" in config_data and not isinstance(config_data["providers"], list):
                console.print("[red]Error:[/red] 'providers' must be a list")
                raise typer.Exit(1)

            if "defaults" in config_data and not isinstance(config_data["defaults"], dict):
                console.print("[red]Error:[/red] 'defaults' must be a dictionary")
                raise typer.Exit(1)

            console.print("[green]Configuration is valid.[/green]")

            # A key under 'defaults' that nothing reads is accepted and has no effect, so
            # name it. The read keys are the config_defaults.get(...) calls in this module.
            read_defaults = {
                "providers",
                "providers_by_subagent",
                "timeout",
                "max_retries",
                "enable_degradation",
                "output_format",
            }
            for key in config_data.get("defaults", {}):
                if key not in read_defaults:
                    # Text, not markup: the key is the user's own text.
                    line = f"defaults.{key}: not read by this version"
                    console.print(Text(line, style="yellow"))
            # A misspelt or alias subagent key is accepted too, and never applies.
            by_subagent = config_data.get("defaults", {}).get("providers_by_subagent")
            if by_subagent is not None:
                for line in _providers_by_subagent_problems(by_subagent):
                    console.print(Text(line, style="yellow"))
        except yaml.YAMLError as e:
            console.print(f"[red]Error:[/red] Invalid YAML: {e}")
            raise typer.Exit(1)
        return

    # --get: Get config value
    if get_key:
        if not config_file.exists():
            console.print("[red]Error:[/red] No configuration file found")
            raise typer.Exit(1)

        config_data = _load_config(expand_env=False)  # never print a resolved secret
        value = _get_nested_value(config_data, get_key)
        if value is None:
            console.print(f"[yellow]Key not found:[/yellow] {get_key}")
            raise typer.Exit(1)

        if isinstance(value, (dict, list)):
            print(json.dumps(value, indent=2))
        else:
            print(value)
        return

    # --set: Set config value
    if set_key:
        if set_value is None:
            console.print("[red]Error:[/red] --set requires a value argument")
            console.print("Usage: council config --set KEY VALUE")
            raise typer.Exit(1)

        config_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Raw bytes, not _load_config(): no ${VAR} expansion, a broken file is an
            # error rather than {}, and the file's own line endings survive.
            raw = config_file.read_bytes().decode("utf-8") if config_file.exists() else ""
            new_raw = _set_config_value_in_text(raw, set_key, set_value)
            _write_config_atomically(config_file, new_raw)
        except (OSError, ValueError, yaml.YAMLError) as e:
            console.print(f"[red]Error:[/red] {config_file} was not changed: {e}")
            console.print("Edit it directly with: council config --edit")
            raise typer.Exit(1)

        console.print(f"[green]Set {set_key} = {set_value}[/green]")
        return

    # --edit: Open in editor
    if edit:
        if not config_file.exists():
            console.print("[yellow]Config file doesn't exist. Creating default...[/yellow]")
            config_dir.mkdir(parents=True, exist_ok=True)
            default_cfg = (
                "# LLM Council Configuration\n\n"
                "defaults:\n  providers:\n"
                "    - openrouter\n  timeout: 120\n"
            )
            config_file.write_text(default_cfg)

        editor = os.environ.get("EDITOR", "vi")
        # Security: validate editor doesn't contain shell metacharacters
        # Allow paths like /usr/bin/vim but reject shell injection attempts
        shell_metacharacters = ";|&$`()<>!\n\r\t"
        if not editor or any(c in editor for c in shell_metacharacters):
            console.print("[red]Error:[/red] Invalid EDITOR environment variable")
            raise typer.Exit(1)
        try:
            subprocess.run([editor, str(config_file)], check=False)
        except FileNotFoundError:
            console.print(f"[red]Error:[/red] Editor '{editor}' not found")
            raise typer.Exit(1)
        return

    # No flags provided - show usage
    console.print("Usage: council config [OPTIONS]")
    console.print("\nOptions:")
    console.print("  --show      Show current configuration")
    console.print("  --init      Initialize default configuration")
    console.print("  --path      Show config file path")
    console.print("  --validate  Validate configuration file")
    console.print("  --get KEY   Get config value by key")
    console.print("  --set KEY VALUE  Set config value")
    console.print("  --edit      Open config in $EDITOR")


@app.command()
def version() -> None:
    """Show version information."""
    console = _get_console()
    console.print(f"LLM Council v{__version__}")


if __name__ == "__main__":
    app()
