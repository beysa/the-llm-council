"""Admit only native releases covered by the synthetic contract matrix."""

from __future__ import annotations

import os
import re
import shutil
import sys

# The batch file npm writes for a package bin that is a native executable: it finds its
# own directory (%~dp0) and runs the executable with every argument (%*). Line breaks,
# letter case and the spaces before %* may vary; nothing else may. npm writes the target
# with backslashes only: a drive (:) or a forward slash could make os.path.join leave
# %dp0%, which cmd.exe never does, so the resolver would name another executable.
_NPM_EXECUTABLE_SHIM = re.compile(
    r"@ECHO off\r?\n"
    r"GOTO start\r?\n"
    r":find_dp0\r?\n"
    r"SET dp0=%~dp0\r?\n"
    r"EXIT /b\r?\n"
    r":start\r?\n"
    r"SETLOCAL\r?\n"
    r"CALL :find_dp0\r?\n"
    r'"%dp0%\\(?P<target>[^"%!\r\n/:]+\.exe)" +%\*(?:\r?\n)?',
    re.IGNORECASE,
)


def _which(command: str) -> str | None:
    """shutil.which, without the current directory Windows searches before PATH.

    There Python looks in the current directory first (from 3.12 unless
    NoDefaultCurrentDirectoryInExePath is set, always before), so a codex.cmd in the
    directory Council runs from would win over the installed CLI. Only absolute PATH
    directories are searched (an empty or relative entry is the current directory too),
    each by shutil.which itself, so its PATHEXT rules stay as they are. A name with a
    directory part is the caller's own choice and is looked up as given.
    """
    if sys.platform != "win32" or os.path.dirname(command):
        return shutil.which(command)
    path = os.environ.get("PATH", os.defpath)
    directories = [entry for entry in path.split(os.pathsep) if os.path.isabs(entry)]
    if sys.version_info >= (3, 12):
        # A name with a directory part skips the current directory but keeps PATHEXT.
        for directory in directories:
            if found := shutil.which(os.path.join(directory, command)):
                return found
        return None
    # Before 3.12 such a name skips PATHEXT, and the current directory is put first
    # unless the path lists it: list it last and refuse a match found only there.
    found = shutil.which(command, path=os.pathsep.join([*directories, os.curdir]))
    return None if found is None or os.path.dirname(found) == os.curdir else found


def selected_cli_path(path: str | None, command: str) -> str | None:
    """Resolve before isolated children change cwd; retain the selected entrypoint."""
    selected = path or _which(command)
    if selected is None:
        return None
    return os.path.abspath(_which(selected) or selected)


def npm_shim_target(path: str) -> str | None:
    """The executable an npm cmd shim runs with all of its arguments, or None.

    Any other batch file (another template, one more command or argument, a variable in
    the path, a file that does not exist) names nothing: what it would run is unknown.
    """
    try:
        with open(path, "rb") as shim_file:
            text = shim_file.read().decode("ascii")
    except (OSError, UnicodeDecodeError):
        return None
    shim = _NPM_EXECUTABLE_SHIM.fullmatch(text)
    if shim is None:
        return None
    target = os.path.normpath(os.path.join(os.path.dirname(path), *shim["target"].split("\\")))
    return target if os.path.isfile(target) else None


def native_identity(path: str | None) -> dict[str, str | None]:
    """Safe, request-local identity, not a dump of subprocess output or environment."""
    return {
        "cli_path": path,
        "cli_realpath": os.path.realpath(path) if path else None,
        "cli_version": None,
    }


def check_verified_version(
    observed: str, verified: tuple[str, ...], *, path: str, code: int | None
) -> None:
    """Version/help compatibility cannot prove tool or instruction isolation."""
    if code != 0 or observed not in verified:
        raise RuntimeError(
            f"unsupported or unverified CLI version at {path!r}: observed {observed!r} "
            f"(exit {code}); native-tested versions: {', '.join(verified)}. "
            "Untested updates remain unsupported and require native contract verification."
        )
