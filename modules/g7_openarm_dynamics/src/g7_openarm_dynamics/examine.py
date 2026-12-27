"""How good a contact model is on trials it has never seen, next to what one would get without it.

way       error of the parts' way after each tick, by contact mode, against
            nothing   the parts stay where they are
            command   they go as the commands go, from where they are now
force     error of the load between the parts (simulated trials only)
mode      share of each mode's samples that are recognised, and how long after it began a stuck
          contact is noticed when one in twenty free samples may be a false alarm
warning   of windows after which the load goes over a limit: how many are foretold 100 ms ahead,
          at the same false alarm rate, by the model and by what the motors feel now
spread    share of the truths within the model's own 50 % and 90 % ranges
doubt     whether the members disagree more where the error is larger
fast      the way alone, where the parts are only being brought to each other (pool.FAST); every
          other number leaves these windows out
long      error after going on from the model's own predictions, up to half a second

Every number comes with the trials' own scatter where it matters: trials are drawn again, not
windows, because the windows of one trial are not independent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .frames import Contact, wrapped
from .labels import STUCK
from .model import ContactModel, _spread
from .pool import FAST, Errors, Pool, Truth
from .window import COORDINATES, MODES, Window

GROUPS = {"s mm": (0,), "x y mm": (1, 2), "tilt deg": (3, 4), "turn deg": (5,)}
FALSE_ALARMS = 0.05


@dataclass
class Taken:
    """Windows of a pool and everything the model says about them."""

    window: Window
    q_cmd: Tensor
    grip_cmd: Tensor
    truth: Truth
    mode: Tensor  # (N, 4)
    slip: Tensor
    pose: Tensor  # (N, 6)
    way: Tensor  # (E, N, K, 6)
    way_sd: Tensor
    load: Tensor
    load_sd: Tensor
    doubt: Tensor  # (N, K)
    command: Tensor  # (N, K, 6) way of the commands
    felt: Tensor  # (N, 6) load by the motor torques of the last 50 ms alone


def take(
    model: ContactModel, pool: Pool, errors: Errors, count: int, seed: int = 0, batch: int = 4096
) -> Taken:
    g = torch.Generator(pool.device).manual_seed(seed)
    count = min(count, len(pool))
    chosen = pool.ends[torch.randperm(len(pool), generator=g, device=pool.device)[:count]]
    parts = []
    for ends in torch.sort(chosen).values.split(batch):
        window, q_cmd, grip_cmd, truth = pool.draw(ends, errors, g)
        reading = model.read(window)
        ahead = model.ahead(window, q_cmd, grip_cmd)
        parts.append(
            Taken(
                window,
                q_cmd,
                grip_cmd,
                truth,
                reading.mode,
                reading.slip,
                reading.pose,
                ahead.pose,
                ahead.pose_sd,
                ahead.load,
                ahead.load_sd,
                ahead.doubt,
                _commanded(model, window, q_cmd),
                _felt(model, window),
            )
        )
    return _joined(parts)


def only(x: Any, on: Tensor) -> Any:
    """The windows ``on`` (N,) of what take returned."""
    values = {}
    for name in x.__dataclass_fields__:
        v = getattr(x, name)
        if not isinstance(v, Tensor):
            values[name] = only(v, on)
        elif name in ("way", "way_sd", "load", "load_sd") and v.dim() == 4:
            values[name] = v[:, on]
        else:
            values[name] = v[on]
    return type(x)(**values)


def _joined(parts: list[Any]) -> Any:
    first = parts[0]
    values = {}
    for name in first.__dataclass_fields__:
        some = [getattr(p, name) for p in parts]
        if isinstance(some[0], Tensor):
            along = 1 if name in ("way", "way_sd", "load", "load_sd") and some[0].dim() == 4 else 0
            values[name] = torch.cat(some, along)
        else:
            values[name] = _joined(some)
    return type(first)(**values)


def _commanded(model: ContactModel, window: Window, q_cmd: Tensor) -> Tensor:
    n, k = q_cmd.shape[:2]
    q = torch.cat([window.q_cmd[:, -1:], q_cmd], 1).reshape(-1, 14)
    axis, in_hand = (
        T[:, None].expand(n, k + 1, 4, 4).reshape(-1, 4, 4) for T in (window.axis, window.in_hand)
    )
    c = Contact(model.arms, q, axis, in_hand, model.setup.hands).coordinates.reshape(n, k + 1, 6)
    return wrapped(c[:, 1:] - c[:, :1])


def _felt(model: ContactModel, window: Window) -> Tensor:
    from .frames import wrenches

    hands = list(model.setup.hands)
    at = Contact(model.arms, window.q[:, -1], window.axis, window.in_hand, hands, True)
    torque = (window.tau - window.tau_cmd)[:, -5:].mean(1).reshape(-1, 2, 7)[:, hands]
    return wrenches(at.levers(), torque)[:, 0]


# ---------------------------------------------------------------- numbers


def rms(x: Tensor) -> float:
    return float(torch.sqrt(torch.nanmean(x**2)))


def examine(model: ContactModel, pool: Pool, errors: Errors, count: int = 20000) -> dict[str, Any]:
    t = take(model, pool, errors, count)
    fast = t.truth.fast
    out: dict[str, Any] = {"trials": pool.trials}
    if fast.sum() >= 50:
        out["fast"] = _fast(only(t, fast))
    t = only(t, ~fast)
    out["windows"] = len(t.mode)
    guess = t.way.mean(0)
    truth = t.truth
    out["way"] = {
        name: {
            "model": [rms((guess - truth.way)[:, k, list(c)]) for k in range(guess.shape[1])],
            "command": [rms((t.command - truth.way)[:, k, list(c)]) for k in range(guess.shape[1])],
            "nothing": [rms(truth.way[:, k, list(c)]) for k in range(guess.shape[1])],
        }
        for name, c in GROUPS.items()
    }
    out["way by mode"] = {
        mode: {
            name: [
                rms(x[on][:, -1, list(c)])
                for x in (guess - truth.way, t.command - truth.way, truth.way)
            ]
            for name, c in GROUPS.items()
        }
        for i, mode in enumerate(MODES)
        if torch.any(on := truth.mode == i)
    }
    out["interval"] = _interval(guess, t, pool.trials)
    out["place"] = {
        name: [
            rms(
                (t.pose - truth.pose)[:, list(c)][..., None]
                if name != "turn deg"
                else wrapped(t.pose - truth.pose)[:, 5]
            )
        ]
        for name, c in GROUPS.items()
    }
    out["mode"] = _modes(t)
    if torch.any(torch.isfinite(truth.load)):
        load = t.load.mean(0)
        out["load"] = {
            "force N": [rms((load - truth.load)[:, k, :3]) for k in range(load.shape[1])],
            "torque N m": [rms((load - truth.load)[:, k, 3:]) for k in range(load.shape[1])],
            "nothing": [rms(truth.load[..., :3]), rms(truth.load[..., 3:])],
            "as now": rms((truth.load_now[:, None] - truth.load)[:, -1, :3]),
        }
        out["warning"] = _warning(t)
    out["spread"] = _coverage(t)
    if model.members > 1:
        out["doubt"] = _doubt(t, model)
    return out


def _fast(t: Taken) -> dict[str, Any]:
    """The parts on their way to each other: only how well their way is foretold."""
    way, truth = t.way.mean(0), t.truth.way
    tries = {"model": way, "command": t.command, "nothing": torch.zeros_like(truth)}
    return {
        "windows": len(truth),
        "doubt": float(t.doubt[:, -1].mean()),
        "way": {
            name: {who: rms((x - truth)[:, -1, list(c)]) for who, x in tries.items()}
            for name, c in GROUPS.items()
        },
        "apart": float((t.mode.argmax(-1) == 0)[t.truth.mode == 0].float().mean()),
    }


def _interval(guess: Tensor, t: Taken, trials: int) -> dict[str, list[float]]:
    """95 % of (model / command) error of the way along s and across, trials drawn again."""
    owner = t.truth.from_
    rng = torch.Generator(owner.device).manual_seed(0)
    out = {}
    for name in ("s mm", "x y mm"):
        c = list(GROUPS[name])
        sums = []
        for x in (guess, t.command):
            e = (x - t.truth.way)[:, -1, c].pow(2).sum(-1)
            sums.append(torch.zeros(trials, device=e.device).index_add_(0, owner, e))
        drawn = torch.randint(trials, (2000, trials), generator=rng, device=owner.device)
        ratio = torch.sqrt(sums[0][drawn].sum(1) / sums[1][drawn].sum(1))
        out[name] = [float(torch.sqrt(sums[0].sum() / sums[1].sum()))]
        out[name] += [float(torch.quantile(ratio, q)) for q in (0.025, 0.975)]
    return out


def _modes(t: Taken) -> dict[str, Any]:
    known = t.truth.mode >= 0
    truth, said = t.truth.mode[known], t.mode[known]
    guess = said.argmax(-1)
    table = torch.zeros(4, 4, device=truth.device)
    table.index_put_((truth, guess), torch.ones(len(truth), device=truth.device), accumulate=True)
    there = table.sum(1) > 0
    recall = table.diagonal() / table.sum(1).clamp_min(1)
    precision = table.diagonal() / table.sum(0).clamp_min(1)
    top = said.max(-1).values
    bins = torch.clamp((top * 10).long(), 0, 9)
    gap = 0.0
    for b in range(10):
        if torch.any(on := bins == b):
            gap += float(
                on.float().mean() * (top[on].mean() - (guess == truth)[on].float().mean()).abs()
            )
    out = {
        "recall": {m: float(recall[i]) for i, m in enumerate(MODES) if there[i]},
        "precision": {m: float(precision[i]) for i, m in enumerate(MODES) if there[i]},
        "balanced": float(recall[there].mean()),
        "table": table.long().tolist(),
        "calibration error": gap,
    }
    slip = t.truth.slip
    if torch.any(slip >= 0):
        out["slip auc"] = {
            n: auc(t.slip[:, i], slip[:, i] > 0) for i, n in enumerate(("turn", "slide"))
        }
    return out


def auc(score: Tensor, on: Tensor) -> float:
    """Chance that a random case scores above a random other one."""
    if not torch.any(on) or torch.all(on):
        return float("nan")
    rank = torch.argsort(torch.argsort(score)).double() + 1
    n = float(on.sum())
    return float((rank[on].sum() - n * (n + 1) / 2) / (n * (len(on) - n)))


def _warning(t: Taken, limits: tuple[float, ...] = (10.0, 15.0)) -> dict[str, Any]:
    """Whether the force goes over a limit within the next 100 ms and is not over it yet."""
    size = torch.linalg.vector_norm(t.truth.load[..., :3], dim=-1).max(1).values
    now = torch.linalg.vector_norm(t.truth.load_now[:, :3], dim=-1)
    load = torch.linalg.vector_norm(t.load[..., :3], dim=-1).mean(0).max(1).values
    felt = torch.linalg.vector_norm(t.felt[:, :3], dim=-1)
    out = {}
    for limit in limits:
        below = now < limit
        on = (size > limit)[below]
        if on.sum() < 20:
            continue
        row: dict[str, float] = {"cases": int(on.sum())}
        for name, score in (("model", load[below]), ("motors", felt[below])):
            bar = torch.quantile(
                score[~on][:: max(int((~on).sum()) // 100000, 1)], 1 - FALSE_ALARMS
            )
            row[name] = float((score[on] > bar).float().mean())
            row[f"{name} auc"] = auc(score, on)
        out[f"{limit:g} N"] = row
    return out


def _coverage(t: Taken) -> dict[str, list[float]]:
    """Of the members taken together: their mean, and variance within and between them."""
    out = {}
    for name, mean, sd, truth in (
        ("way", t.way, t.way_sd, t.truth.way),
        ("load", t.load, t.load_sd, t.truth.load),
    ):
        known = torch.isfinite(truth)
        if not torch.any(known):
            continue
        whole = torch.sqrt(sd.pow(2).mean(0) + _spread(mean))
        z = ((truth - mean.mean(0)).abs() / whole)[known]
        out[name] = [float((z < q).float().mean()) for q in (0.6745, 1.6449)]
    return out


def _doubt(t: Taken, model: ContactModel) -> dict[str, float]:
    error = (
        ((t.way.mean(0) - t.truth.way)[:, -1] / model.scales.parts_sd[-1, :6])
        .pow(2)
        .mean(-1)
        .sqrt()
    )
    doubt = t.doubt[:, -1]
    ranks = torch.stack([torch.argsort(torch.argsort(x)).float() for x in (error, doubt)])
    high = doubt > torch.quantile(doubt[:: max(len(doubt) // 100000, 1)], 0.9)
    return {
        "mean": float(doubt.mean()),
        "rank correlation": float(torch.corrcoef(ranks)[0, 1]),
        "error in the most doubtful tenth": float(error[high].pow(2).mean().sqrt()),
        "error elsewhere": float(error[~high].pow(2).mean().sqrt()),
    }


# ---------------------------------------------------------------- in time


@torch.no_grad()
def noticed(model: ContactModel, pool: Pool, errors: Errors, least: int = 15) -> dict[str, Any]:
    """How long after a contact got stuck, for ``least`` samples or more, the model says so."""
    g = torch.Generator(pool.device).manual_seed(2)
    said = torch.full((len(pool.mode),), float("nan"), device=pool.device)
    for ends in pool.ends.split(8192):
        window, *_ = pool.draw(ends, errors, g)
        said[ends] = model.read(window).mode[:, STUCK]
    mode, p = pool.mode.cpu().numpy(), said.cpu().numpy()
    free = (mode >= 0) & (mode != STUCK) & np.isfinite(p)
    if not np.any(free) or not np.any(mode == STUCK):
        return {}
    bar = float(np.quantile(p[free], 1 - FALSE_ALARMS))
    owner, late, missed = pool.owner.cpu().numpy(), [], 0
    begins = np.flatnonzero((mode == STUCK) & np.r_[False, (mode[:-1] != STUCK) & (mode[:-1] >= 0)])
    for b in begins:
        e = b
        while e < len(mode) and mode[e] == STUCK and owner[e] == owner[b]:
            e += 1
        if e - b < least or not np.isfinite(p[b]):
            continue
        hit = np.flatnonzero(p[b:e] > bar)
        if len(hit):
            late.append(hit[0] / pool_hz(pool))
        else:
            missed += 1
    if not late:
        return {"cases": missed, "missed": missed}
    return {
        "cases": len(late) + missed,
        "missed": missed,
        "median s": float(np.median(late)),
        "90 % s": float(np.quantile(late, 0.9)),
    }


def pool_hz(pool: Pool) -> float:
    return 100.0


@torch.no_grad()
def long(
    model: ContactModel, pool: Pool, errors: Errors, count: int = 4096, rounds: int = 5
) -> dict[str, Any]:
    """Going on from the model's own predictions, ``rounds`` times its horizon."""
    k = model.horizon
    g = torch.Generator(pool.device).manual_seed(3)
    ends = pool.ends[pool.ends + rounds * k + 1 < len(pool.pose)]
    ends = ends[pool.owner[ends] == pool.owner[ends + rounds * k]]
    way = torch.linalg.vector_norm(pool.pose[ends + k, :3] - pool.pose[ends, :3], dim=-1)
    ends = ends[way < FAST]
    ends = ends[torch.randperm(len(ends), generator=g, device=pool.device)[:count]]
    window, _, _, _ = pool.draw(ends, errors, g)
    # The zero positions that were drawn are in the commands of the window already.
    zero = (
        window.q_cmd
        - pool.signals["q_cmd"][
            ends[:, None] + torch.arange(1 - pool.history, 1, device=pool.device)
        ]
    )[:, :1]
    way = torch.zeros(len(ends), 6, device=pool.device)
    out: dict[str, Any] = {
        "s": [],
        "model": {n: [] for n in GROUPS},
        "nothing": {n: [] for n in GROUPS},
        "command": {n: [] for n in GROUPS},
    }
    told = torch.zeros_like(way)
    for i in range(rounds):
        after = ends[:, None] + torch.arange(1, k + 1, device=pool.device) + i * k
        q_cmd, grip_cmd = pool.signals["q_cmd"][after] + zero, pool.signals["grip_cmd"][after]
        told = told + _commanded(model, window, q_cmd)[:, -1]
        way = way + model.ahead(window, q_cmd, grip_cmd).pose.mean(0)[:, -1]
        window = model.advance(window, q_cmd, grip_cmd)
        truth = pool.pose[after[:, -1]] - pool.pose[ends]
        out["s"].append((i + 1) * k / model.hz)
        for name, c in GROUPS.items():
            for who, x in (("model", way), ("command", told), ("nothing", torch.zeros_like(way))):
                out[who][name].append(rms((x - truth)[:, list(c)]))
    return out


@torch.no_grad()
def speed(
    model: ContactModel, device: str, sizes: tuple[int, ...] = (1, 256, 4096)
) -> dict[str, dict[str, float]]:
    """Milliseconds for ``read`` and for ``ahead`` over the whole horizon, by number of windows."""
    m = model.to(device)
    out = {}
    for n in sizes:
        o = torch.zeros(n, m.history, 14, device=device)
        T = torch.eye(4, device=device).expand(n, 4, 4)
        w = Window(o, o, o, o, o, o, o, o, o[..., :2], o[..., :2], T, T)
        plan = o[:, : m.horizon], o[:, : m.horizon, :2]
        row = {}
        for name, f in (
            ("read", lambda w=w: m.read(w)),
            ("ahead", lambda w=w, plan=plan: m.ahead(w, *plan)),
        ):
            f()
            rounds = 0
            _wait(device)
            begin = time.perf_counter()
            while rounds < 5 or time.perf_counter() - begin < 0.5:
                f()
                _wait(device)
                rounds += 1
            row[name] = (time.perf_counter() - begin) / rounds * 1e3
        out[str(n)] = row
    return out


def _wait(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


__all__ = ["COORDINATES", "examine", "long", "noticed", "speed", "take"]
