"""Shows each picture of a recorded video when it arrived, without encoding it again.

The recorder's file says that the pictures came at an even rate, its .csv when they did. Encoding a
trial again, one picture per step, takes longer than anyone wants to wait for a page. Copying the
packets with other times takes a fraction of a second.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..layout import FloatArray

WITHIN_S = 0.012  # a picture may be shown this much early or late
SHORT_S = 0.2  # a video may end this much before the trial
MOST = 100  # lines in the expression for ffmpeg
LEAST_S = 0.001  # between two pictures


def copy(source: Path, times: FloatArray, seconds: float, goal: Path) -> bool:
    """``times``: when each picture arrived, in s since the start of a trial of ``seconds``.

    False where encoding is needed: for a codec that browsers do not know, and where pictures are
    missing at the end, which would make this video shorter than those of the other cameras.
    """
    ffmpeg = shutil.which("ffmpeg")
    codec, begin, step, count = _packed(source)
    if ffmpeg is None or codec != "h264" or step <= 0:
        return False
    if len(times) < 2 or abs(count - len(times)) > 1 or seconds - times[-1] > SHORT_S:
        return False
    times = np.concatenate([[0.0], times[1:]])  # the first picture also fills the time before it
    if np.diff(times).min() <= 0 or len(pieces := lines(times)) > MOST:
        return False

    options = f"-map 0:v:0 -c copy -bsf:v {setts(pieces, begin, step)}".split()
    command = [ffmpeg, "-loglevel", "error", "-y", "-copyts", "-i", str(source)]
    done = subprocess.run([*command, *options, str(goal)])
    return done.returncode == 0


def setts(pieces: list[tuple[int, float, float]], begin: float, step: float) -> str:
    """ffmpeg's filter that moves the packets of an even file onto ``pieces``, see lines().

    In the file, picture N has PTS = begin + N * step. The decoding times, which are earlier, go
    along the same lines, so the order stays right. Before picture 0 the first line goes on.
    No commas: ffmpeg 4.4 (Ubuntu 22.04) takes one for the end of the filter, even in quotes, so
    abs(x)/x stands in for gte(,). It is never 0/0, a picture's number is whole and x is not.
    """
    terms: list[str] = []
    last = (0.0, 0.0)
    for first, at_zero, rate in pieces:
        change = f"({at_zero - last[0]:.6f}+({rate - last[1]:.9f})*N)"
        past = f"(N-{first - 0.5})"
        terms.append(f"(1+abs{past}/{past})/2*{change}" if terms else change)
        last = (at_zero, rate)
    new = f"({'+'.join(terms)})/TB".replace("N", f"((@*TB-{begin:.6f})/{step:.9f})")
    return "setts=" + ":".join(f"{ts}='{new.replace('@', ts.upper())}'" for ts in ("pts", "dts"))


def _packed(source: Path) -> tuple[str, float, float, int]:
    """(codec, time of the first picture, s from one to the next, pictures) of a file at an even
    rate, whichever program wrote it. The rate that a file states itself can be a little off."""
    nothing = ("", 0.0, 0.0, 0)
    ffprobe = shutil.which("ffprobe")  # comes with ffmpeg
    if ffprobe is None:
        return nothing
    wanted = "-select_streams v:0 -show_entries stream=codec_name:packet=pts_time -of json"
    command = [ffprobe, "-v", "error", *wanted.split(), str(source)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        return nothing
    found = json.loads(done.stdout)
    at = np.sort([float(packet.get("pts_time", "nan")) for packet in found.get("packets", [])])
    if len(at) < 2 or not found.get("streams") or np.isnan(at).any():
        return nothing
    step = (at[-1] - at[0]) / (len(at) - 1)
    if np.abs(at - at[0] - step * np.arange(len(at))).max() > 0.25 * step:
        return nothing
    return str(found["streams"][0].get("codec_name")), float(at[0]), float(step), len(at)


def lines(times: FloatArray) -> list[tuple[int, float, float]]:
    """(first picture, seconds at picture 0, seconds per picture) of lines close to ``times``."""
    found: list[tuple[int, float, float]] = []
    first, before = 0, -np.inf
    while first < len(times):
        start = max(float(times[first]), before + LEAST_S)
        low, high, end = LEAST_S, np.inf, first + 1
        while end < len(times):
            n, passed = end - first, float(times[end]) - start
            new_low, new_high = (
                max(low, (passed - WITHIN_S) / n),
                min(high, (passed + WITHIN_S) / n),
            )
            if new_low > new_high:
                break
            low, high, end = new_low, new_high, end + 1
        rate = LEAST_S if end == first + 1 else (low + high) / 2
        found.append((first, start - rate * first, rate))
        before = start + rate * (end - 1 - first)
        first = end
    return found
