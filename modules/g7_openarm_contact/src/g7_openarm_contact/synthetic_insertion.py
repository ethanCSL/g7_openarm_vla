"""Made-up recordings of parts pushed into each other, with known truth.

An operator script against a quasi-static contact model, as in synthetic.py, whose arms,
OptiTrack and noise are used as they are: only what the two parts do is new. Both hands are
springs behind their commands; the part rests on the face until it is over the hole, and
then rubs, jams or goes in to the bottom. It checks the program, not the physics.
"""

from __future__ import annotations

import numpy as np

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.gravity import GravityModel
from g7_openarm_optitrack.kinematics import TcpKinematics

from .config import InsertionConfig
from .labels import ENGAGED, FACE, JAMMED, NO_CONTACT
from .recording import RawRecording
from .synthetic import (
    GRASP_OPENNESS,
    RELEASED_OPENNESS,
    SIM_HZ,
    Noise,
    World,
    _direction,
    _placed,
    _random_pose,
    _Trace,
    _track,
    record,
)

SCENARIOS = ("straight", "search", "missed", "jam", "wedged", "stopped", "slip", "dropped", "lost")
EXPECTED = {
    "straight": "success",
    "search": "success",
    "missed": "never_inserted",
    "jam": "jam",
    "wedged": "jam",
    "stopped": "incomplete",
    "slip": "success",
    "dropped": "dropped",
    "lost": "bolt_dropped",
}
PUSH_N = (3.0, 5.0)  # what the operator lets the hands push with, most of the time
HARD_N = 12.0  # ... and against a jam
BLOCKED_N = 5.0  # truth calls it jammed while it is pushed with more and stands still


def play_insertion(
    scenario: str, rng: np.random.Generator, part: InsertionConfig, support: str
) -> dict[str, np.ndarray]:
    """Every state at SIM_HZ, in the columns of synthetic.play_trial."""
    dt = 1.0 / SIM_HZ
    k = {"right": rng.uniform(0.35, 0.6), "left": rng.uniform(0.3, 0.5)}  # N/mm
    if support == "fixture":
        k["left"] = 30.0
    give = 1 / k["right"] + 1 / k["left"]
    rub = rng.uniform(0.5, 2.0)  # N in the hole
    push = rng.uniform(*PUSH_N)
    wide = rng.uniform(1.5, 4.0) if scenario in ("search", "missed") else rng.uniform(0.0, 0.8)
    way = _direction(rng)
    lat = lat_free = way * wide
    tilt = _direction(rng) * rng.uniform(0.1, 0.8)
    turn = (
        np.radians(rng.uniform(-0.4, 0.4) * part.turn_play)
        if part.turn_play
        else rng.uniform(-3, 3)
    )
    stop_at = {
        "jam": rng.uniform(0.3, 0.7) * part.depth,
        "wedged": part.chamfer + rng.uniform(1.0, 2.0),
        "stopped": rng.uniform(0.4, 0.7) * part.depth,
    }.get(scenario, np.inf)
    weak_n = 0.6 * push if scenario == "slip" else np.inf  # the pads let the part slide
    slides = rng.uniform(2.0, 5.0) if scenario == "slip" else 0.0
    h_c = rng.uniform(-65.0, -50.0)
    grip_s, s, inside, held, lost = 0.0, h_c, False, True, False
    fall = bolt_fall = force = 0.0
    openness, phase, since = GRASP_OPENNESS, "wait", 0.0
    trace = _Trace()

    for _ in range(60 * SIM_HZ):
        since += dt
        hand = h_c - force / k["right"]
        goal = hand + push / k["right"]  # the hand's command that pushes with `push`
        before = phase
        if phase == "wait" and since > 1.0:
            phase = "approach"
        elif phase == "approach":
            h_c += (12.0 if h_c > -10.0 else 50.0) * dt
            if scenario == "lost" and h_c > -30.0:
                lost, phase = True, "leave"
            elif scenario == "dropped" and h_c > -25.0:
                phase = "open"
            elif force > push:
                phase = "search"
        elif phase == "search":
            h_c += (goal - h_c) * dt / 0.1
            r = max(wide * (1 - since / 2.5), 0.0 if scenario != "missed" else 1.2)
            angle = 2 * np.pi * 0.6 * since
            c, sn = np.cos(angle), np.sin(angle)
            lat_free = r * np.array([c * way[0] - sn * way[1], sn * way[0] + c * way[1]])
            if inside:
                phase = "insert"
            elif since > 5.0:
                phase = "leave"
        elif phase == "insert":
            h_c += min(12.0, 40.0 * max(push - force, -1.0)) * dt
            if scenario in ("jam", "wedged") and s > stop_at - 0.05:
                phase = "force"
            elif (scenario == "stopped" and s > stop_at - 0.05) or (
                s > part.depth - 0.02 and force > push
            ):
                phase = "hold"
        elif phase == "force":
            h_c += 8.0 * dt if force < HARD_N else 0.0
            if since > 4.0:
                phase = "open"
        elif phase == "hold":
            if scenario == "stopped":  # given up: hardly pushed any more
                h_c += (hand + 1.0 / k["right"] - h_c) * dt / 0.1
            if since > 0.8:
                phase = "open"
        elif phase == "open":
            h_c += (s - grip_s - h_c) * dt / 0.1  # stop pushing before letting go
            if since > 0.4:
                openness = min(openness + 0.9 * dt, RELEASED_OPENNESS)
            held = held and openness < GRASP_OPENNESS + 0.02
            if since > 0.9:
                phase = "leave"
        elif phase == "leave":
            h_c -= 30.0 * dt
            if since > 2.0:
                break
        if phase != before:
            since = 0.0

        # ---- contact
        slipping = False
        bolt_fall += dt if lost else 0.0
        if lost and held:
            s = h_c + grip_s
        elif not held and not inside:
            fall += dt
        elif held:
            free = h_c + grip_s
            off = float(np.linalg.norm(lat_free))
            if not inside:
                rest = float(np.clip(part.chamfer - off, 0.0, part.chamfer))
                inside = rest >= part.chamfer - 0.2 and free > rest
                s = min(free, rest)
            else:
                drag = rub if s < min(stop_at, part.depth) else 1e3
                gap = free - s
                if abs(gap) / give > drag:
                    s += gap - np.sign(gap) * drag * give
                s = min(s, part.depth, stop_at)
            force = (free - s) / give
            if force > weak_n and slides > 0:
                back = min((force - weak_n) * give, slides, 0.02)
                grip_s -= back
                slides -= back
                force -= back / give
                slipping = True
        else:
            force = 0.0
        if inside:
            target, tip = 0.05 * way, tilt * 0.2
            if scenario == "wedged":
                tip = tilt / np.linalg.norm(tilt) * 1.0
            lat = lat + (target - lat) * dt / 0.05
        else:
            lat, tip = lat_free, tilt
        mode = NO_CONTACT
        stands = s >= stop_at - 0.05 and scenario in ("jam", "wedged")
        if lost:
            mode = NO_CONTACT
        elif inside and stands and force > BLOCKED_N:
            mode = JAMMED
        elif inside:
            mode = ENGAGED if s > part.chamfer else FACE
        elif force > 0.05:
            mode = FACE
        trace.add(
            s=s, theta=turn, lat_x=lat[0], lat_y=lat[1], tilt_x=tip[0], tilt_y=tip[1],
            hand_cmd=h_c, turn_cmd=0.0, hand=h_c - force / k["right"], turn=0.0,
            push=force / k["left"], twist=0.0, force=force, torque=0.0, openness=openness,
            held=held, fall=fall, mode=mode, crossed=False, slip=slipping, bolt_s=0.0, bolt_t=0.0,
            bolt_slip=lost, bolt_fall=bolt_fall,
        )  # fmt: skip
    out = {name: np.asarray(v, dtype=np.float64) for name, v in trace.columns.items()}
    out["drops"] = np.empty(0)
    return out


def make_insertion(
    scenario: str,
    seed: int,
    world: World,
    kin: TcpKinematics,
    part: InsertionConfig,
    noise: Noise | None = None,
    support: str = "still",
) -> RawRecording:
    if support == "fixture" and scenario == "lost":
        raise ValueError("a fixture does not lose the part")
    rng = np.random.default_rng([seed, SCENARIOS.index(scenario), 77])
    trace = play_insertion(scenario, rng, part, support)
    meta = {
        "trial": f"insert-{scenario}-{support}-{seed:03d}",
        "session": "synthetic",
        "scenario": scenario,
        "support": support,
        "bolt_held_by": "fixture" if support == "fixture" else "left",
        "synthetic": True,
    }
    return record(trace, world, kin, rng, noise or Noise(), meta, GravityModel(), support)


def make_hand_inserted(
    world: World, part: InsertionConfig, rng: np.random.Generator, noise: Noise
) -> tuple[RawRecording, RawRecording]:
    """What the calibration needs: pushed in and pulled almost out by hand, and slid about on
    the face. A round part is also turned in the hole."""
    where = _random_pose(rng, np.pi, 0.5)

    def recording(name: str, s, theta, lateral, tilt, t) -> RawRecording:
        moving = where @ _placed(s, theta, lateral, tilt)
        poses = {
            "bolt": np.tile(where @ se3.inv(world.axis_in_bolt), (len(t), 1, 1)),
            "nut": moving @ world.nut_in_axis,
        }
        mocap = {k: _track(T, t, world, noise, rng) for k, T in poses.items()}
        return RawRecording({"trial": name, "synthetic": True}, mocap)

    def wobble(t: np.ndarray, size: float) -> np.ndarray:
        f, p = rng.uniform(0.4, 1.0, 2), rng.uniform(0, 6, 2)
        return size * np.sin(2 * np.pi * f[:, None] * t + p[:, None])

    t = np.arange(0.0, 14.0, 1 / 120.0)
    x = np.clip((t - 1.5) / 11.0, 0, 1)
    s = part.depth - 0.9 * part.depth * np.sin(np.pi * 4 * x) ** 2
    theta = np.zeros(len(t)) if part.turn_play else 1.2 * np.sin(2 * np.pi * 3 * x)
    inserted = recording("inserted", s, theta, wobble(t, 0.04), wobble(t, 0.1), t)
    t = np.arange(0.0, 6.0, 1 / 120.0)
    about = wobble(t, 3.0) + np.array([[4.0], [0.0]])
    touch = recording("touch", np.zeros(len(t)), np.zeros(len(t)), about, wobble(t, 0.3), t)
    return inserted, touch
