"""The suite must exercise the checkout it lives in, not another copy of the package."""

from __future__ import annotations

from pathlib import Path

import llm_council


def test_llm_council_is_imported_from_this_checkout():
    # An editable install of another checkout (the main clone, when this one is a
    # worktree) would otherwise win, and every test would judge that code instead.
    expected = Path(__file__).resolve().parents[1] / "src" / "llm_council"
    imported = Path(llm_council.__file__).resolve().parent
    assert imported == expected, (
        f"the tests under {expected.parents[1]} imported llm_council from {imported}; "
        'see pythonpath = ["src"] in [tool.pytest.ini_options]'
    )
