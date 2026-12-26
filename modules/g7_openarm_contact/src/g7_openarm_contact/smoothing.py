"""Centred local straight-line fits on a uniform grid with missing samples.

Labels are made offline, so every filter here looks both ways and adds no delay.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _box(x: FloatArray, half: int) -> FloatArray:
    """Sum over the samples [i - half, i + half] that exist."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    return c[np.minimum(i + half + 1, len(x))] - c[np.maximum(i - half, 0)]


def local_line(y: npt.ArrayLike, half: int, hz: float) -> tuple[FloatArray, FloatArray]:
    """Level and slope [1/s] at every sample of the line through its neighbours.

    NaN samples are left out; NaN where fewer than half of the window is there.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        parts = [local_line(column, half, hz) for column in y.T]
        return np.stack([p[0] for p in parts], 1), np.stack([p[1] for p in parts], 1)
    ok = np.isfinite(y)
    t = np.arange(len(y)) / hz
    level, slope, _ = _regress(t, np.where(ok, y, 0.0), ok, half)
    return level, slope


def _regress(
    x: FloatArray, y: FloatArray, ok: npt.NDArray[np.bool_], half: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Per sample: the local line's value there, its slope, and sum of (x - mean x)^2."""
    w = ok.astype(np.float64)
    x0 = np.where(ok, x, 0.0)
    n = _box(w, half)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = _box(x0, half) / n, _box(y * w, half) / n
        sxx = _box(x0 * x0, half) - n * mx * mx
        sxy = _box(x0 * y * w, half) - n * mx * my
        slope = np.where(sxx > 1e-12, sxy / np.maximum(sxx, 1e-12), 0.0)
        level = my + slope * (x - mx)
    few = n < half + 1
    level[few], slope[few] = np.nan, np.nan
    return level, slope, np.where(few, 0.0, np.maximum(sxx, 0.0))


def local_ratio(x: FloatArray, y: FloatArray, half: int) -> tuple[FloatArray, FloatArray]:
    """Slope dy/dx over the window around every sample, and sum of (x - mean x)^2."""
    ok = np.isfinite(x) & np.isfinite(y)
    _, slope, sxx = _regress(x - np.nanmean(x), np.where(ok, y, 0.0), ok, half)
    return slope, sxx


def robust_sigma(residual: npt.ArrayLike) -> float:
    """Standard deviation from the median absolute deviation, ignoring NaN."""
    r = np.asarray(residual, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def runs(mask: npt.ArrayLike) -> list[tuple[int, int]]:
    """[start, stop) of every stretch of True."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edge = np.flatnonzero(m[1:] != m[:-1])
    return [(int(a), int(b)) for a, b in zip(edge[::2], edge[1::2], strict=True)]
