"""The parameter file of the OptiTrack driver: which rigid bodies it publishes.

`ros2 launch` reads the installed copy; a build copies the source over it. Both are written, so
that neither a build nor the lack of one loses a change. The driver reads it when it starts.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
from collections.abc import Iterable
from pathlib import Path

DRIVER = "mocap_optitrack_driver"
_ENTRY = re.compile(
    r"^([ \t]+)(\d+):[^\n]*\n"
    r"([ \t]+)name:[ \t]*[\"']?([^\"'#\n]*?)[\"']?[ \t]*(?:#[^\n]*)?(?:\n|$)",
    re.M,
)


def rigid_bodies(text: str) -> list[str]:
    """The names under rigid_bodies: in the driver's parameter file."""
    _, found, rest = text.partition("rigid_bodies:")
    names = re.findall(r"^\s+name:\s*[\"']?([^\"'#\n]+?)[\"']?\s*(?:#.*)?$", rest, re.M)
    return names if found else []


def _entries(text: str) -> list[re.Match[str]]:
    found = list(_ENTRY.finditer(text, text.index("rigid_bodies:")))
    if not found:
        raise ValueError("rigid_bodies: has no entry to copy the layout from")
    return found


def with_bodies(text: str, names: Iterable[str]) -> str:
    """The parameter file with more rigid bodies at the end of its list."""
    entries = _entries(text)
    last = entries[-1]
    outer, inner, number = last[1], last[3], max(int(m[2]) for m in entries)
    more = "".join(
        f'{outer}{number + i}:\n{inner}name: "{name}"\n' for i, name in enumerate(names, 1)
    )
    head = text[: last.end()]
    return head + ("" if head.endswith("\n") else "\n") + more + text[last.end() :]


def without_bodies(text: str, names: Iterable[str]) -> str:
    """The parameter file without these. The others keep their numbers, which are only keys."""
    gone = set(names)
    for entry in reversed(_entries(text)):
        if entry[4] in gone:
            text = text[: entry.start()] + text[entry.end() :]
    return text


def with_only(text: str, names: Iterable[str]) -> str:
    """The parameter file with exactly these rigid bodies."""
    names = list(names)
    if not names:
        raise ValueError("the driver needs at least one rigid body")
    listed = rigid_bodies(text)
    text = with_bodies(text, [name for name in names if name not in listed])
    return without_bodies(text, [name for name in listed if name not in names])


def parameter_files(setup: Iterable[str]) -> tuple[list[Path], list[Path]]:
    """The driver's yaml files with a rigid_bodies: list: installed ones, sources. ``setup``:
    the files to source before the driver, of [mocap] in console.toml."""
    workspaces = {
        Path(os.path.expanduser(p)).parents[1]
        for p in setup
        if Path(p).name.startswith("setup.") and Path(p).parent.name == "install"
    }
    installed, sources = [], []
    for ws in workspaces:
        share = ws / "install" / DRIVER / "share" / DRIVER
        installed += [p for p in share.glob("**/*.yaml") if "rigid_bodies:" in p.read_text()]
        sources += [
            p
            for p in (ws / "src").glob(f"**/{DRIVER}/config/*.yaml")
            if "rigid_bodies:" in p.read_text()
        ]
    return installed, sources


def write(path: Path, text: str) -> None:
    """Leaves the file as it was in <name>.yaml.before, and never half a file."""
    shutil.copy2(path, path.with_suffix(".yaml.before"))
    real = path.resolve()  # colcon build --symlink-install
    part = real.with_name(f".{real.name}.part")
    try:
        part.write_text(text)
        shutil.copymode(real, part)
        part.replace(real)
    finally:
        with contextlib.suppress(OSError):
            part.unlink()


def value(text: str, key: str) -> str | None:
    """A plain value of the parameter file."""
    m = re.search(rf"^\s*{key}:\s*[\"']?([^\"'#\s]+)", text, re.M)
    return m[1] if m else None
