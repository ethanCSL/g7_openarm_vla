"""A recording as one HTML file: the monitor's page with every report in it.

It opens in any browser without Python, network or robot, and can be scrubbed.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from g7_openarm_contact.recording import RawRecording
from g7_openarm_optitrack.calibration import Calibration

from .monitor import UPDATE_HZ, Monitor
from .server import PAGE, SCRIPTS
from .sources import ReplaySource


def reports(rec: RawRecording, arms: Calibration | None) -> dict[str, Any]:
    """Every report of one recording, computed as they would be live."""
    source = ReplaySource(rec)
    monitor = Monitor(source, arms)

    def times() -> Iterator[float]:
        steps = int((source.stop - source.start) * UPDATE_HZ)
        yield from source.start + np.arange(1, steps + 1) / UPDATE_HZ

    return {
        "name": rec.trial,
        "hello": monitor.hello(),
        "snaps": [monitor.step(t) for t in times()],
    }


def write_page(trials: list[dict[str, Any]], path: Path, demo: bool = False) -> None:
    """``demo``: the console with pretended programs, which plays the trials when asked to."""
    page = _read("index.html")
    # "</" would end the script element early.
    data = json.dumps(trials, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    scripts = [*SCRIPTS[:-1], "demo.js", SCRIPTS[-1]] if demo else SCRIPTS
    code = "\n".join(_read(name) for name in scripts)
    name = "TASK_DEMO" if demo else "TASK_REPLAY"
    tags = "\n    ".join(f'<script src="{name}"></script>' for name in SCRIPTS)
    for tag, inline in (
        ('<link rel="stylesheet" href="style.css" />', f"<style>\n{_read('style.css')}</style>"),
        (tags, f"<script>window.{name}={data};</script>\n<script>\n{code}</script>"),
    ):
        if page.count(tag) != 1:
            raise RuntimeError(f"page/index.html must hold {tag} once")
        page = page.replace(tag, inline)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def _read(name: str) -> str:
    return (PAGE / name).read_text(encoding="utf-8")
