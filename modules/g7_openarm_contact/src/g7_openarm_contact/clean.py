"""Step 2: drop frames that are not a measurement, then bridge short dropouts.

Dropped: non-finite and all-zero poses, a pose repeated bit for bit (Motive lost
the body), frames above the marker error limit, single outliers (Hampel test
against the local median) and short runs of poses the body cannot have reached
(two markers swapped). Longer dropouts are bridged on the common grid only when
a rigidly attached body stayed visible; anything else stays invalid.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation, Slerp

from g7_openarm_optitrack import se3

from .config import CleanConfig
from .recording import BodyTrack
from .smoothing import runs

SWAP_RUN_S = 0.5  # a jump away and back within this long is a run of wrong poses
EDGE_SAMPLES = 5  # averaged on each side of a dropout


def _continuous(q: np.ndarray) -> np.ndarray:
    """Quaternions with signs chosen so neighbours lie on the same side."""
    sign = np.cumprod(np.concatenate([[1.0], np.where(np.sum(q[1:] * q[:-1], 1) < 0, -1.0, 1.0)]))
    return q * sign[:, None]


def _turn_deg(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    dot = np.clip(np.abs(np.sum(q0 * q1, axis=-1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


def valid_frames(track: BodyTrack, cfg: CleanConfig) -> np.ndarray:
    """(N,) True where a frame is a measurement of the body's pose."""
    pose = track.pose
    ok = np.all(np.isfinite(pose), axis=1) & np.any(pose[:, :3] != 0.0, axis=1)
    ok &= np.linalg.norm(pose[:, 3:], axis=1) > 0.5
    if track.error is not None:
        ok &= ~(track.error * 1e3 > cfg.max_marker_error)
    same = np.concatenate([[False], np.all(pose[1:] == pose[:-1], axis=1)])
    for start, stop in runs(same):
        if stop - start >= cfg.frozen_repeats:
            ok[start:stop] = False
    ok[ok] = _inliers(track.t[ok], pose[ok], cfg)
    return ok


def _inliers(t: np.ndarray, pose: np.ndarray, cfg: CleanConfig) -> np.ndarray:
    n = len(t)
    if n < 3:
        return np.ones(n, dtype=bool)
    p, q = pose[:, :3] * 1e3, _continuous(pose[:, 3:])
    size = (min(cfg.outlier_window, n), 1)
    q_med = median_filter(q, size=size, mode="nearest")
    q_med /= np.linalg.norm(q_med, axis=1, keepdims=True)
    off = np.linalg.norm(p - median_filter(p, size=size, mode="nearest"), axis=1)
    turn = _turn_deg(q, q_med)
    ok = off <= max(cfg.outlier_mm, 5.0 * 1.4826 * float(np.median(off)))
    ok &= turn <= max(cfg.outlier_deg, 5.0 * 1.4826 * float(np.median(turn)))

    keep = np.flatnonzero(ok)
    if len(keep) < 3:
        return ok
    dt = np.maximum(np.diff(t[keep]), 1e-3)
    jump = np.linalg.norm(np.diff(p[keep], axis=0), axis=1) / dt > cfg.max_speed * 1e3
    jump |= _turn_deg(q[keep][1:], q[keep][:-1]) / dt > cfg.max_turn_rate
    edges = np.flatnonzero(jump) + 1
    for a, b in itertools.pairwise(edges):
        if t[keep[b]] - t[keep[a]] < SWAP_RUN_S:
            ok[keep[a:b]] = False
    return ok


def bridge(
    T: dict[str, np.ndarray],
    valid: dict[str, np.ndarray],
    body: str,
    partners: tuple[str, ...],
    hz: float,
    cfg: CleanConfig,
) -> np.ndarray:
    """Fill dropouts of ``body`` on the grid from a partner it did not move against.

    The pose of the body relative to the partner before and after the dropout
    must agree; in between it is interpolated and carried by the partner. Edits
    ``T`` and ``valid`` in place and returns where it filled.
    """
    filled = np.zeros(len(valid[body]), dtype=bool)
    for start, stop in runs(~valid[body]):
        before = slice(max(start - EDGE_SAMPLES, 0), start)
        after = slice(stop, stop + EDGE_SAMPLES)
        if (stop - start) / hz > cfg.max_partner_gap or start < EDGE_SAMPLES:
            continue
        edges = np.concatenate([valid[body][before], valid[body][after]])
        if len(edges) < 2 * EDGE_SAMPLES or not all(edges):
            continue
        for partner in partners:
            if partner not in T or not all(valid[partner][before.start : after.stop]):
                continue
            rel = [se3.mean_pose(se3.inv(T[partner][e]) @ T[body][e]) for e in (before, after)]
            change = se3.inv(rel[0]) @ rel[1]
            if (
                np.linalg.norm(change[:3, 3]) * 1e3 > cfg.partner_mm
                or se3.angle_deg(change) > cfg.partner_deg
            ):
                continue
            a = (np.arange(start, stop) - start + 1) / (stop - start + 1)
            between = np.tile(np.eye(4), (stop - start, 1, 1))
            between[:, :3, 3] = (1 - a)[:, None] * rel[0][:3, 3] + a[:, None] * rel[1][:3, 3]
            ends = Rotation.from_matrix(np.stack([r[:3, :3] for r in rel]))
            between[:, :3, :3] = Slerp([0.0, 1.0], ends)(a).as_matrix()
            T[body][start:stop] = T[partner][start:stop] @ between
            valid[body][start:stop] = True
            filled[start:stop] = True
            break
    return filled
