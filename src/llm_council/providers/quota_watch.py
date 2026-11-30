"""Skip a subscription seat that quota-watch has just seen spent, without sending a request.

quota-watch is a separate local tool that reads the OpenCode Go usage meters and the Ollama Cloud
balance, and keeps one JSON snapshot per subscription in ``%LOCALAPPDATA%/quota-watch`` (or
``QUOTA_WATCH_DIR``). When a snapshot read within the last five minutes says the subscription is
blocked and its recovery time has not passed, the seat reports a spent allowance at once, in the
same billing wording the adapters use for a 429, so the degradation policy fails over to the next
hop immediately. The fallback chain itself does not change: this saves a doomed request, and with
Ollama its rate-limit retries; it grants no paid fallback that was not configured already.

Any doubt sends the request: a missing, damaged, stale, future-dated or unknown-schema snapshot,
one whose reset time has passed, one read with another key (its ``account`` is a fingerprint of the
key that read it), a seat without a key, and ``COUNCIL_QUOTA_WATCH=off``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

FRESH_SECONDS = 300
_NAMES = {"opencode-go": "OpenCode Go", "ollama": "Ollama Cloud"}


def _state_dir() -> Path:
    configured = os.environ.get("QUOTA_WATCH_DIR")
    if configured:
        return Path(configured)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "quota-watch"


def _moment(value: object) -> dt.datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else None


def _fingerprint(key: str) -> str:
    """quota-watch's account fingerprint: the first 12 hex digits of the key's SHA-256."""
    return hashlib.sha256(key.strip().encode("utf-8")).hexdigest()[:12]


def spent_reason(provider: str, key: str | None, now: dt.datetime | None = None) -> str | None:
    """A billing-worded reason when quota-watch's fresh snapshot of this key shows ``provider`` spent."""
    if os.environ.get("COUNCIL_QUOTA_WATCH", "").strip().lower() in ("0", "off", "false", "no"):
        return None
    if not key or not key.strip():
        return None
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        data = json.loads((_state_dir() / f"{provider}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != 1 or data.get("provider") != provider:
        return None
    if data.get("account") != _fingerprint(key):
        return None  # read with another key: maybe another account
    if data.get("availability") != "blocked":
        return None
    observed = _moment(data.get("observedAt"))
    if observed is None:
        return None
    age = (now - observed).total_seconds()
    if not 0 <= age <= FRESH_SECONDS:
        return None
    recovers = _moment(data.get("recoversAt"))
    if recovers is not None and recovers <= now:
        return None  # the reset has passed: let the request find out
    until = f"until {recovers.isoformat()}" if recovers else "until its allowance resets"
    return (
        f"{_NAMES.get(provider, provider)} usage limit reached (quota-watch reading {int(age)} s old): "
        f"the plan does not include more usage {until}; no request was sent."
    )
