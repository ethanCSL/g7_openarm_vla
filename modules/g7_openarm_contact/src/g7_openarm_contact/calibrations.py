"""Which calibration a recording was made with.

Where the marker plates sit, and with them where a thread starts, holds for the recordings
made with one calibration and no others. So every recording keeps a copy of the calibrations
of its moment, and processed trials go to one folder per calibration:

    logs/calibrations/<id>/                calibration.json (arms), thread.json, peg.json, ...
    logs/recordings/<trial>.npz            meta["calibration"] = <id>
    logs/contact/processed/<id>/<trial>.npz

An id is when the newest of the files was written, and a few digits of what is in them.
"""

from __future__ import annotations

import hashlib
import shutil
import time
from collections.abc import Iterable
from pathlib import Path

from g7_openarm_optitrack.dataset import DEFAULT_CALIBRATION

from .config import ContactConfig

LOG_DIR = Path("logs") / "contact"
KEPT = Path("logs") / "calibrations"
FREE_FILE = "free_motion.json"


def parts_file(cfg: ContactConfig) -> str:
    """What the calibration of a pair of parts is called: thread.json, or peg.json."""
    return f"{cfg.record.nut_body}.json" if cfg.insertion else "thread.json"


def current(arms: Path = DEFAULT_CALIBRATION, parts: Path = LOG_DIR) -> list[Path]:
    """The calibration files that are in use now."""
    return [path for path in (arms, *sorted(parts.glob("*.json"))) if path.is_file()]


def identity(files: Iterable[Path]) -> str | None:
    files = sorted(files, key=lambda p: p.name)
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    newest = max(path.stat().st_mtime for path in files)
    return f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(newest))}-{digest.hexdigest()[:4]}"


def keep(files: list[Path] | None = None, kept: Path = KEPT) -> str | None:
    """Copy the calibrations in use, unless that was done already. Returns their id, None
    when there are none yet or they cannot be copied: a recording is worth more than this."""
    try:
        files = current() if files is None else files
        name = identity(files)
        if name is not None and not (kept / name).is_dir():
            partial = kept / f".{name}.partial"
            partial.mkdir(parents=True, exist_ok=True)
            for path in files:
                shutil.copy2(path, partial / path.name)
            partial.replace(kept / name)
    except OSError as e:
        print(f"\nWARNING the calibration was not kept with the recording: {e}")
        return None
    return name


def of(meta: dict, name: str, fallback: Path, kept: Path = KEPT) -> Path:
    """The file a recording was made with, else the one in use now."""
    if known := meta.get("calibration"):
        path = kept / known / name
        if path.is_file():
            return path
    return fallback
