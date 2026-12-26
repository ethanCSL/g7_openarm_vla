"""Made-up recordings with known truth, to test the processing before there is real data.

A trial is played by an operator script against a quasi-static contact model at
1 kHz: both hands are springs behind their commands (the arms' low MIT gains),
the nut sticks to the right hand and the bolt to the left one up to a slip torque,
the nut rests on the thread start (which it climbs and drops off when turned
backwards), catches when it is turned forwards past the start in line with the bolt,
and then follows the helix within its play. The bolt is in the left hand, which
stands still, travels, or turns against the right one, or in a fixture (SUPPORTS).
From that come joint angles (inverse kinematics of the real arm model), commands,
torques (gravity, friction, contact) and OptiTrack poses with noise, slow bias,
delay, jitter, dropouts and wrong frames.

It checks the program, not the physics: stiffness, friction and noise are
plausible guesses, and scores on these trials say nothing about scores on the
robot. The labels never see the truth or the parameters below.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial.transform import Rotation

from g7_openarm_optitrack import se3
from g7_openarm_optitrack.calibration import Calibration
from g7_openarm_optitrack.gravity import GravityModel
from g7_openarm_optitrack.kinematics import TcpKinematics

from .config import ThreadConfig
from .labels import ENGAGED, FACE, JAMMED, MODES, NO_CONTACT
from .pipeline import Processed
from .recording import ARM_SLICE, ARMS, BodyTrack, RawRecording, RobotStream
from .thread import screw

SCENARIOS = ("success", "spin", "cross_thread", "jam", "slip", "stuck", "dropped", "free")
# What can go wrong with the bolt when a gripper holds it, and a jam too strong for the pads.
SCENARIOS += ("bolt_slip", "bolt_push", "bolt_jam", "nut_jam", "bolt_lost")
BOLT_SCENARIOS = ("bolt_slip", "bolt_push", "bolt_jam", "bolt_lost")
SUPPORTS = ("still", "travel", "counter", "fixture")
EXPECTED = {
    "success": "success",
    "spin": "never_engaged",
    "cross_thread": "cross_thread",
    "jam": "jam",
    "slip": "success",
    "stuck": "stuck_to_pad",
    "dropped": "dropped",
    "bolt_slip": "success",
    "bolt_push": "success",
    "bolt_jam": "jam",
    "nut_jam": "jam",
    "bolt_lost": "bolt_dropped",
}

SIM_HZ = 1000
BLOCKED_NM = 1.0  # truth calls the nut jammed while it is held back against this torque
# Both hands at the bolt with every joint well inside its limits. The right hand points along
# the bolt, so J5 alone turns the nut; the left one holds the bolt across.
START = {
    "left": np.array([0.288, 0.338, 0.454, -1.611, -1.052, 0.189, -0.174]),
    "right": np.array([-0.762, 2.437, 0.531, -1.956, 0.0, 0.0, 0.0]),
}
# The lowlevel's limits (reference_generator.py), the same for both arms.
JOINT_MIN = np.array([-1.39, -0.17, -0.52, -2.44, -1.57, -0.78, -1.57])
JOINT_MAX = np.array([3.49, 3.31, 1.04, 0.0, 1.57, 0.78, 1.57])
SPARE = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
HOLD_TO_END = 0.07  # m from the left TCP to the end of the bolt it holds
STIFFNESS = np.array([75.0, 35.0, 30.0, 39.0, 12.0, 7.0, 15.5])  # Nm/rad, MIT kp near WORK
FRICTION = np.array([0.65, 0.68, 0.52, 0.99, 0.13, 0.135, 0.14])  # Nm, g7_openarm.xml
FRICTION_SPREAD = 0.15  # ... goes up and down by this much along each joint
FRICTION_REACH = (0.004, 0.02)  # rad a joint turns until its friction has turned round
DAMPING = np.array([0.24, 0.24, 0.27, 0.27, 0.03, 0.03, 0.03])
GRASP_OPENNESS, RELEASED_OPENNESS = 0.27, 0.45
BOLT_OPENNESS = 0.2  # of the left gripper around the bolt
FIRM_NM = 4.0  # slip torque of a good grasp, more than the arms can put on it
WEAK_NM = (0.4, 0.9)  # ... of rubber pads on a nut or bolt, when a jam is to make it slip
TRAVEL_MM, TRAVEL_DEG = 20.0, 4.0  # how far a travelling left hand goes, each way
IDLE_LEFT = np.array([-0.08, 0.14, 0.0])  # m, the left hand beside a bolt in a fixture
# The lowlevel's reference stops running ahead of a blocked joint (reference_generator.py:
# from 0.05 rad on, fully at 0.15 rad), so both hands together wind up about this far.
MAX_WINDUP = np.radians(11.0)
STROKE = np.radians(45.0)  # the wrist turns the nut from -STROKE to +STROKE


@dataclass(frozen=True)
class World:
    """What stays the same between the recordings of one session."""

    base: np.ndarray  # OptiTrack world -> base_link
    base_marker: np.ndarray  # X: base_link in the base rigid body
    hand_marker: dict[str, np.ndarray]  # Y: gripper rigid body in the TCP frame
    axis_in_bolt: np.ndarray  # A
    nut_in_axis: np.ndarray  # B
    axis_in_base: np.ndarray  # bolt axis frame C in base_link, where the trials start
    axis_in_left: np.ndarray  # C in the left TCP, as grasped
    axis_in_right: np.ndarray  # nut axis frame N in the right TCP, as grasped
    joint_zero: np.ndarray  # (14,) true angle minus reported angle [rad]
    phase: float  # [rad] angle at which the thread starts meet
    touch: float  # [mm] s of a nut that dropped onto the thread start
    climb: float  # [mm] how far it climbs in a turn backwards
    delay: float  # [s] OptiTrack stamps late by this much


@dataclass(frozen=True)
class Noise:
    pos_mm: float = 0.05  # per frame
    rot_deg: float = 0.08
    bias_mm: float = 0.08  # slow drift (seconds)
    bias_deg: float = 0.05
    jitter: float = 0.0005  # s, time stamps
    outliers: float = 0.002  # share of frames
    dropouts: float = 0.12  # per second and body, 0.02 to 0.3 s long
    held_dropouts: float = 0.3  # ... of a bolt with a gripper around it
    torque: float = 0.06  # Nm
    joint: float = 0.0002  # rad

    @classmethod
    def none(cls) -> Noise:
        return cls(*[0.0] * 10)


@dataclass
class _Trace:
    """The contact model's states at SIM_HZ, millimetres and radians in the frame C."""

    columns: dict[str, list] = field(default_factory=dict)

    def add(self, **values: float) -> None:
        for name, value in values.items():
            self.columns.setdefault(name, []).append(value)


def _random_pose(rng: np.random.Generator, angle: float, offset: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis *= rng.uniform(0.3, 1.0) * angle / np.linalg.norm(axis)
    return se3.from_rotvec(axis, rng.uniform(-1, 1, 3) * offset)


def make_world(rng: np.random.Generator, kin: TcpKinematics, thread: ThreadConfig) -> World:
    # C's z is where the right hand points. The left hand holds the bolt HOLD_TO_END behind its
    # end, its x axis along the bolt, turned about it the way that hand points.
    axis = kin.tcp("right", START["right"][None])[0]
    left_hand = kin.tcp("left", START["left"][None])[0]
    x = -axis[:3, 2]
    z = left_hand[:3, 2] - x * (x @ left_hand[:3, 2])
    z /= np.linalg.norm(z)
    left_hand[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    left_hand[:3, 3] = axis[:3, 3] + HOLD_TO_END * axis[:3, 2]
    return World(
        base=_random_pose(rng, np.pi, 1.5),
        base_marker=_random_pose(rng, np.pi, 0.2),
        hand_marker={arm: _random_pose(rng, np.pi, 0.07) for arm in ARMS},
        axis_in_bolt=_random_pose(rng, np.pi, 0.05),
        nut_in_axis=_random_pose(rng, np.pi, 0.05),
        axis_in_base=axis,
        axis_in_left=se3.inv(left_hand) @ axis,
        axis_in_right=np.eye(4),
        joint_zero=np.radians(rng.normal(0.0, 0.6, 14)),
        phase=rng.uniform(-np.pi, np.pi),
        touch=rng.uniform(1.0, 1.6),
        climb=0.6 * thread.pitch,
        delay=rng.uniform(0.005, 0.03),
    )


# ---------------------------------------------------------------- contact


def play_trial(
    scenario: str,
    rng: np.random.Generator,
    world: World,
    thread: ThreadConfig,
    support: str = "still",
) -> dict[str, np.ndarray]:
    """Operator and contact model: every state at SIM_HZ. The right hand is commanded, and
    the states are given, against where the bolt is commanded to be."""
    dt = 1.0 / SIM_HZ
    per_rad = thread.lead / (2 * np.pi)
    k_axial = {"right": rng.uniform(0.35, 0.6), "left": rng.uniform(0.3, 0.5)}  # N/mm
    k_turn = {"right": rng.uniform(12, 18), "left": rng.uniform(12, 18)}  # Nm/rad
    if support == "fixture":
        k_axial["left"], k_turn["left"] = 30.0, 400.0
    give_axial = 1 / k_axial["right"] + 1 / k_axial["left"]
    give_turn = 1 / k_turn["right"] + 1 / k_turn["left"]
    running = rng.uniform(0.02, 0.08)  # Nm, turning the nut on its thread
    weak = np.sort(rng.uniform(6.0, 25.0, 6))
    weak_for = rng.uniform(0.25, 0.7)  # s the pads let go, from each of those times
    grip_nm = rng.uniform(*WEAK_NM) if scenario == "nut_jam" else FIRM_NM
    hold_nm = rng.uniform(*WEAK_NM) if scenario == "bolt_jam" else FIRM_NM
    # Pushed back by the nut, the bolt slides through the left gripper until its head stops it.
    hold_n = rng.uniform(1.0, 1.8) if scenario == "bolt_push" else np.inf
    slides = rng.uniform(3.0, 9.0) if scenario == "bolt_push" else 0.0
    bolt_s = bolt_t = bolt_fall = 0.0  # the bolt in what holds it: mm, rad, s of falling
    lost = False
    lost_early = scenario == "bolt_lost" and rng.random() < 0.5
    push = rng.uniform(2.0, 4.0)  # N
    speed = np.radians(rng.uniform(45, 80))
    tolerance_mm, tolerance_deg = 0.7, 2.0
    lateral = _direction(rng) * rng.uniform(0.1, 0.5)
    tilt = _direction(rng) * rng.uniform(0.2, 1.4)
    if scenario == "spin":
        lateral = _direction(rng) * rng.uniform(1.0, 1.6)
    if scenario == "cross_thread":
        tilt = _direction(rng) * rng.uniform(2.6, 3.4)
    jams = scenario in ("jam", "bolt_jam", "nut_jam")
    jam_after = rng.uniform(0.5, 1.5) if jams else np.inf  # turns on the thread
    cross_turns = rng.uniform(0.25, 0.5)
    goal = np.radians(rng.uniform(400, 560)) if not jams else np.inf

    # Nut on bolt: s, theta. Hand: command h_c, turn_c; grasp offsets grip_s, grip_t.
    # The thread starts meet after 20 to 70 deg of turning backwards.
    # The hands start well apart, so the wave of `record` cannot touch.
    h_c, turn_c = rng.uniform(-65.0, -50.0), rng.uniform(0.3, 0.7)
    grip_s, grip_t = 0.0, world.phase + rng.uniform(0.35, 1.2) - turn_c
    s, theta = h_c, turn_c + grip_t
    engaged = jammed = crossed = carried = fallen = False
    on_since, cross_since = 0.0, 0.0
    held, openness = True, GRASP_OPENNESS
    phase_name, since = "wait", 0.0
    lat, til = lateral.copy(), tilt.copy()
    fall = 0.0
    released_total = 0
    trace = _Trace()
    steps = int(100 * SIM_HZ)
    past_drop = rng.uniform(0.15, 0.4)  # rad
    dropped_at, strokes, stuck_strokes = -np.inf, 0, 0
    if scenario == "free":
        return _free_motion(rng, h_c, turn_c, grip_t, lateral, tilt)

    def go(name: str) -> None:
        nonlocal phase_name, since
        phase_name, since = name, 0.0

    for step in range(steps):
        since += dt
        loose = bool(np.any((step * dt > weak) & (step * dt < weak + weak_for)))
        grip_torque = 0.5 * running if loose and scenario == "slip" else grip_nm
        hold_torque = 0.5 * running if loose and scenario == "bolt_slip" else hold_nm
        force_before = trace.columns["force"][-1] if trace.columns else 0.0
        hand = trace.columns["hand"][-1] if trace.columns else h_c
        # ---- operator
        follow = hand + push / k_axial["right"]
        if phase_name == "wait" and since > 1.0:
            go("approach")
        elif phase_name == "approach":
            h_c += (12.0 if h_c > -10.0 else 50.0) * dt
            if force_before > push:
                go("settle")
            if lost_early and h_c > -30.0:
                lost = True
                go("leave")
        elif phase_name == "settle":
            h_c += (follow - h_c) * dt / 0.1
            if since > 0.4:
                go("backward")
        elif phase_name == "backward":
            h_c += (follow - h_c) * dt / 0.1
            turn_c -= speed * dt
            if theta < dropped_at - past_drop or turn_c < -STROKE:
                go("pause")
        elif phase_name == "pause" and since > 0.3:
            go("open" if scenario in ("stuck", "dropped") else "forward")
        elif phase_name == "forward":
            h_c += (follow - h_c) * dt / 0.1
            wound = turn_c + grip_t - bolt_t - theta
            turn_c += speed * dt if wound < MAX_WINDUP else 0.0
            total = theta - on_since if engaged else 0.0
            blocked = wound >= MAX_WINDUP
            done = engaged and released_total and (total > goal or released_total > 12)
            if blocked or done:
                go("hold")
            elif turn_c > STROKE and jammed and stuck_strokes:
                go("hold")  # a second stroke in vain
            elif turn_c > STROKE:
                strokes += 1
                stuck_strokes += jammed
                if scenario != "spin":
                    go("open")
                else:
                    go("backward" if strokes < 3 else "hold")
        elif phase_name == "hold" and since > 0.8:
            break
        elif phase_name == "open":
            if held:
                h_c += (s + bolt_s - grip_s - h_c) * dt / 0.1  # stop pushing before letting go
            if since > 0.4:
                openness = min(openness + 0.9 * dt, RELEASED_OPENNESS)
            if held and openness > GRASP_OPENNESS + 0.02:
                held = False
                released_total += 1
                carried = scenario == "stuck"
                fallen = scenario == "dropped"
            if since > 0.9:
                lost = scenario == "bolt_lost"
                go("leave" if scenario in ("stuck", "dropped") or lost else "rewind")
        elif phase_name == "leave":
            h_c -= 25.0 * dt
            if since > 2.0:
                break
        elif phase_name == "rewind":
            turn_c -= 1.6 * speed * dt
            # The released hand springs forward: back to the nut.
            h_c += (s + bolt_s - h_c) * dt / 0.2
            if turn_c < -STROKE:
                go("close")
        elif phase_name == "close":
            openness = max(openness - 0.9 * dt, GRASP_OPENNESS)
            if not held and openness <= GRASP_OPENNESS + 0.02:
                held = True
                grip_s, grip_t = s + bolt_s - h_c, theta + bolt_t - turn_c
            if since > 0.6:
                go("forward")

        # ---- contact
        force = torque = 0.0
        slipping = resting = bolt_slipping = False
        bolt_fall += dt if lost else 0.0
        if lost:
            if held:
                s, theta = h_c + grip_s, turn_c + grip_t
            engaged = engaged and not held
        elif carried and not held:
            s, theta = h_c + grip_s, turn_c + grip_t
            ahead = (theta - world.phase) / (2 * np.pi)
            rest = world.touch - world.climb * (1 - (ahead - np.floor(ahead)))
            s = min(s, rest)
            resting = s > rest - 0.05
        elif fallen and not held:
            fall += dt
        else:
            turn_free = turn_c + grip_t - bolt_t if held else theta
            resist = 0.15 * 7e-3 * abs(force_before) + 1e-4
            if engaged:
                resist = running
                if crossed:
                    grown = (theta - cross_since) / (2 * np.pi * cross_turns)
                    resist = 0.1 + 2.5 * max(grown, 0.0) ** 2
                    jammed = jammed or grown > 1.0
                if theta - on_since > 2 * np.pi * jam_after:
                    jammed = True
                if jammed:
                    resist = 6.0
            torque = (turn_free - theta) / give_turn if held else 0.0
            weakest = min(resist, grip_torque, hold_torque)
            if abs(torque) > weakest:
                torque = np.sign(torque) * weakest
                too_far = turn_free - theta - torque * give_turn
                new = theta
                if resist == weakest:
                    new = theta + too_far
                elif hold_torque == weakest:
                    bolt_t += too_far
                    bolt_slipping = True
                else:
                    grip_t -= too_far
                    slipping = True
            else:
                new = theta
            ahead = (new - world.phase) / (2 * np.pi)
            was = (theta - world.phase) / (2 * np.pi)
            wraps = np.floor(ahead) - np.floor(was)
            aligned = np.linalg.norm(lat) < tolerance_mm and force_before > 0.3
            straight = np.linalg.norm(til) < tolerance_deg
            theta = new
            if not engaged and wraps > 0 and aligned and scenario != "spin":
                engaged, on_since = True, theta
                if not straight:
                    crossed, cross_since = True, theta
                helix_zero = world.touch - per_rad * (world.phase + 2 * np.pi * np.floor(ahead))
            elif engaged and theta < on_since - 0.05:
                engaged = crossed = False
            if not engaged and wraps < 0 and force_before > 0.3:
                dropped_at = theta
            free_s = h_c + grip_s - bolt_s if held else s
            if engaged:
                nominal = helix_zero + per_rad * theta
                if crossed:
                    nominal = (
                        helix_zero + per_rad * (cross_since + 0.6 * (theta - cross_since)) - 0.3
                    )
                half = thread.axial_play / 2 * 0.6
                s = float(np.clip(free_s, nominal - half, nominal + half))
            else:
                rest = world.touch - world.climb * (1 - (ahead - np.floor(ahead)))
                s = min(free_s, rest)
                resting = not held and s > rest - 0.05
            force = (free_s - s) / give_axial if held else 0.0
            if force > hold_n and bolt_s < slides:
                back = min((force - hold_n) * give_axial, slides - bolt_s, 0.03)
                bolt_s += back
                force -= back / give_axial
                bolt_slipping = True
        # Axes: in line on the thread, as brought when off it, more tilted when crossed.
        if engaged and not crossed:
            lat_goal, til_goal = lateral * 0.2, tilt * 0.2
        elif crossed:
            grown = float(np.clip((theta - cross_since) / (2 * np.pi * cross_turns), 0, 1.2))
            lat_goal, til_goal = lateral * 0.5, tilt * (1 + 0.6 * grown)
        else:
            lat_goal, til_goal = lateral, tilt
        lat = lat + (lat_goal - lat) * dt / 0.05
        til = til + (til_goal - til) * dt / 0.05
        hand = h_c - force / k_axial["right"]
        mode = NO_CONTACT
        if lost:
            mode = ENGAGED if engaged else NO_CONTACT
        elif (jammed or crossed) and abs(torque) > min(BLOCKED_NM, 0.8 * min(grip_nm, hold_nm)):
            mode = JAMMED
        elif engaged and not crossed:
            mode = ENGAGED
        elif crossed or force > 0.05 or resting:
            mode = FACE
        trace.add(
            s=s,
            theta=theta,
            lat_x=lat[0],
            lat_y=lat[1],
            tilt_x=til[0],
            tilt_y=til[1],
            hand_cmd=h_c,
            turn_cmd=turn_c,
            hand=hand,
            turn=turn_c - torque / k_turn["right"],
            push=force / k_axial["left"],
            twist=torque / k_turn["left"],
            force=force,
            torque=torque,
            openness=openness,
            held=held,
            fall=fall,
            mode=mode,
            crossed=crossed,
            slip=slipping,
            bolt_s=bolt_s,
            bolt_t=bolt_t,
            bolt_slip=bolt_slipping or lost,
            bolt_fall=bolt_fall,
        )
    out = {k: np.asarray(v, dtype=np.float64) for k, v in trace.columns.items()}
    out["drops"] = _drop_times(out, world)
    return out


def _direction(rng: np.random.Generator) -> np.ndarray:
    a = rng.uniform(0, 2 * np.pi)
    return np.array([np.cos(a), np.sin(a)])


def _drop_times(trace: dict[str, np.ndarray], world: World) -> np.ndarray:
    turn = np.floor((trace["theta"] - world.phase) / (2 * np.pi))
    fell = (np.diff(turn) < 0) & (trace["force"][:-1] > 0.3) & (trace["mode"][:-1] == FACE)
    return np.flatnonzero(fell) / SIM_HZ


def _free_motion(rng, h_c, turn_c, grip_t, lateral, tilt) -> dict[str, np.ndarray]:
    """Batch A: both hands move about, never near each other."""
    n = 40 * SIM_HZ
    t = np.arange(n) / SIM_HZ

    def wander(size: float) -> np.ndarray:
        f, p = rng.uniform(0.05, 0.4, 4), rng.uniform(0, 2 * np.pi, 4)
        return size / 2 * np.sum(np.sin(2 * np.pi * f[:, None] * t + p[:, None]), axis=0)

    hand, turn = -80 + wander(8), wander(0.35)
    zero = np.zeros(n)
    out = {
        "s": hand,
        "theta": turn + grip_t,
        "lat_x": wander(12),
        "lat_y": wander(12),
        "tilt_x": wander(3),
        "tilt_y": wander(3),
        "hand_cmd": hand,
        "turn_cmd": turn,
        "hand": hand,
        "turn": turn,
        "push": zero,
        "twist": zero,
        "force": zero,
        "torque": zero,
        "openness": zero + GRASP_OPENNESS,
        "held": zero + 1,
        "fall": zero,
        "mode": zero + NO_CONTACT,
        "crossed": zero,
        "slip": zero,
    }
    out |= {name: zero for name in ("bolt_s", "bolt_t", "bolt_slip", "bolt_fall")}
    out["drops"] = np.empty(0)
    return out


# --------------------------------------------------------------- recording


def solve_ik(kin: TcpKinematics, arm: str, goal: np.ndarray) -> np.ndarray:
    """(N, 7) angles whose TCP is ``goal`` (N, 4, 4), staying near START. Every goal is
    solved from the same start, so the angles are a smooth function of the goal."""

    def rest(q: np.ndarray) -> np.ndarray:
        """Where the spare joint should go: near START, J5 free to turn, away from the limits."""
        low, high = np.maximum(q - JOINT_MIN, 0.1), np.maximum(JOINT_MAX - q, 0.1)
        return 0.3 * (START[arm] - q) * SPARE + 0.01 * (1 / low - 1 / high)

    def newton(q: np.ndarray, target: np.ndarray, rounds: int, home: bool) -> np.ndarray:
        for _ in range(rounds):
            screws = kin.screws(arm, q)
            p = screws.fk[:, :3, 3]
            turn = se3.rotation_vectors(target @ se3.inv(screws.fk))
            twist = np.concatenate([target[:, :3, 3] - p, turn], axis=1)
            J = np.concatenate(
                [np.cross(screws.axis, p[:, None] - screws.point), screws.axis], axis=2
            ).swapaxes(1, 2)
            JT = J.swapaxes(1, 2)
            pinv = JT @ np.linalg.inv(J @ JT + 1e-6 * np.eye(6))
            step = np.einsum("nij,nj->ni", pinv, twist)
            if home:
                step += np.einsum("nij,nj->ni", np.eye(7) - pinv @ J, rest(q))
            q = q + step * np.minimum(1.0, 0.3 / np.maximum(np.abs(step).max(1), 1e-9))[:, None]
        return q

    if np.ptp(goal, axis=0).max() == 0.0:  # a hand told to stand still
        return np.repeat(newton(START[arm][None], goal[:1], 30, True), len(goal), axis=0)
    knots = np.unique(np.linspace(0, len(goal) - 1, max(len(goal) // 20, 2)).round().astype(int))
    q = newton(np.tile(START[arm], (len(knots), 1)), goal[knots], 20, True)
    full = np.stack([np.interp(np.arange(len(goal)), knots, q[:, j]) for j in range(7)], axis=1)
    q = newton(full, goal, 2, False)
    if np.abs(kin.tcp(arm, q) - goal).max() > 1e-3:
        raise RuntimeError(f"the {arm} arm cannot follow this trial")
    if np.any(q < JOINT_MIN) or np.any(q > JOINT_MAX):
        raise RuntimeError(f"this trial takes the {arm} arm past its joint limits")
    return q


def _at(trace: dict[str, np.ndarray], t: np.ndarray, *names: str) -> list[np.ndarray]:
    grid = np.arange(len(trace["s"])) / SIM_HZ
    return [np.interp(t, grid, trace[name]) for name in names]


def _placed(s: np.ndarray, theta: np.ndarray, lat: tuple, tilt: tuple) -> np.ndarray:
    T = screw(s, theta)
    tip = np.stack([*np.radians(np.stack(tilt)), np.zeros(len(s))], axis=1)
    T[:, :3, :3] = Rotation.from_rotvec(tip).as_matrix() @ T[:, :3, :3]
    T[:, 0, 3], T[:, 1, 3] = lat[0] / 1e3, lat[1] / 1e3
    return T


class Travel:
    """Where the bolt is commanded to be, over time: base_link -> C."""

    def __init__(self, rng: np.random.Generator, start: np.ndarray, support: str) -> None:
        self.start, self.support = start, support
        self.size = {"travel": 1.0, "counter": 0.3}.get(support, 0.0)
        self.f = rng.uniform(0.03, 0.1, (6, 2))
        self.p = rng.uniform(0, 2 * np.pi, (6, 2))

    def wander(self, t: np.ndarray) -> np.ndarray:
        """(N, 6) in [-1, 1]; still for the first second."""
        x = np.clip((t - 1.0) / 3.0, 0, 1)[:, None]
        waves = np.sin(2 * np.pi * self.f * t[:, None, None] + self.p).mean(axis=2)
        return x * x * (3 - 2 * x) * waves

    def __call__(self, t: np.ndarray, turn: np.ndarray) -> np.ndarray:
        T = np.tile(self.start, (len(t), 1, 1))
        if self.size:
            w = self.size * self.wander(t)
            T[:, :3, 3] += w[:, :3] * TRAVEL_MM / 1e3
            T[:, :3, :3] = (
                Rotation.from_rotvec(np.radians(w[:, 3:] * TRAVEL_DEG)).as_matrix() @ T[:, :3, :3]
            )
        if self.support == "counter":  # each hand turns half of what the nut is to turn
            T = T @ screw(np.zeros(len(t)), -turn / 2)
        return T


def _fallen(T: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    out = T.copy()
    out[:, 2, 3] -= np.minimum(0.5 * 9.81 * seconds**2, 0.7)
    return out


def _poses(
    trace: dict[str, np.ndarray], t: np.ndarray, world: World, travel: Travel
) -> dict[str, np.ndarray]:
    """True poses in base_link at times ``t``."""
    s, theta, lx, ly, tx, ty = _at(trace, t, "s", "theta", "lat_x", "lat_y", "tilt_x", "tilt_y")
    push, twist, fall = _at(trace, t, "push", "twist", "fall")
    bolt_s, bolt_t, bolt_fall, held = _at(trace, t, "bolt_s", "bolt_t", "bolt_fall", "held")
    axis_cmd = travel(t, _at(trace, t, "turn_cmd")[0])
    there = axis_cmd @ screw(push + bolt_s, twist + bolt_t)
    axis = _fallen(there, bolt_fall)
    nut = there @ _placed(s, theta, (lx, ly), (tx, ty))
    nut = _fallen(nut, np.where(held > 0.5, 0.0, np.maximum(fall, bolt_fall)))
    out = {"axis": axis, "nut": nut}
    for name, h, turn in (("hand", "hand", "turn"), ("hand_cmd", "hand_cmd", "turn_cmd")):
        height, angle = _at(trace, t, h, turn)
        out[name] = (
            axis_cmd @ _placed(height, angle, (lx, ly), (tx, ty)) @ se3.inv(world.axis_in_right)
        )
    in_left = se3.inv(world.axis_in_left)
    out["left"], out["left_cmd"] = axis_cmd @ screw(push, twist) @ in_left, axis_cmd @ in_left
    if travel.support == "fixture":  # the left hand is about its own business
        idle = axis_cmd @ in_left
        idle[:, :3, 3] += IDLE_LEFT + 0.03 * travel.wander(t)[:, :3]
        out["left"] = out["left_cmd"] = idle
    return out


def _measured(T: np.ndarray, t: np.ndarray, noise: Noise, rng: np.random.Generator) -> np.ndarray:
    """OptiTrack's reading of rigid-body poses: noise and slow bias in the body's frame."""
    dt = float(np.median(np.diff(t)))
    a = np.exp(-dt / 4.0)
    drift = np.zeros((len(t), 6))
    kick = rng.normal(size=(len(t), 6)) * np.sqrt(1 - a * a)
    drift[0] = rng.normal(size=6)
    for i in range(1, len(t)):
        drift[i] = a * drift[i - 1] + kick[i]
    white = rng.normal(size=(len(t), 6))
    pos = (white[:, :3] * noise.pos_mm + drift[:, :3] * noise.bias_mm) / 1e3
    rot = np.radians(white[:, 3:] * noise.rot_deg + drift[:, 3:] * noise.bias_deg)
    E = np.tile(np.eye(4), (len(t), 1, 1))
    E[:, :3, :3] = Rotation.from_rotvec(rot).as_matrix()
    E[:, :3, 3] = pos
    return se3.to_pose(T @ E)


def _spoil(pose: np.ndarray, hz: float, noise: Noise, rng: np.random.Generator) -> np.ndarray:
    """Dropouts the way the driver shows them (last pose repeated, or zeros) and wrong frames."""
    pose = pose.copy()
    n = len(pose)
    for i in np.flatnonzero(rng.random(n) < noise.outliers):
        pose[i, :3] += rng.normal(size=3) * 0.02
    for _ in range(rng.poisson(noise.dropouts * n / hz)):
        i, length = rng.integers(20, max(n - 60, 21)), int(rng.uniform(0.02, 0.3) * hz)
        pose[i : i + length] = pose[i - 1] if rng.random() < 0.5 else 0.0
    return pose


def _track(
    T: np.ndarray, t: np.ndarray, world: World, noise: Noise, rng: np.random.Generator
) -> BodyTrack:
    pose = _spoil(_measured(world.base @ T, t, noise, rng), 120.0, noise, rng)
    stamps = np.maximum.accumulate(t + world.delay + rng.normal(size=len(t)) * noise.jitter)
    return BodyTrack(stamps, pose)


def _friction(q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(N, 14) Nm: Dahl friction. It keeps its last value when a joint stops, builds up at a
    different rate in every joint and is not the same all along it, so the model fitted in
    signals.py has the right idea and the wrong numbers."""
    reach, phase = rng.uniform(*FRICTION_REACH, 14), rng.uniform(0, 2 * np.pi, 14)
    z = np.zeros_like(q)
    for i in range(1, len(q)):
        step = q[i] - q[i - 1]
        z[i] = np.sign(step) + (z[i - 1] - np.sign(step)) * np.exp(-np.abs(step) / reach)
    return np.tile(FRICTION, 2) * (1 + FRICTION_SPREAD * np.sin(6 * q + phase)) * z


def record(
    trace: dict[str, np.ndarray],
    world: World,
    kin: TcpKinematics,
    rng: np.random.Generator,
    noise: Noise,
    meta: dict,
    gravity: GravityModel,
    support: str = "still",
    wave: bool = True,
) -> RawRecording:
    """``wave``: both arms first turn to and fro, which fixes the OptiTrack delay."""
    lead_in = 3.0 if wave else 0.0
    duration = len(trace["s"]) / SIM_HZ
    travel, holding = Travel(rng, world.axis_in_base, support), support != "fixture"

    # Robot stream at 100 Hz.
    t_robot = np.arange(0.0, lead_in + duration, 0.01)
    at = np.clip(t_robot - lead_in, 0.0, duration - 1e-3)
    poses = _poses(trace, at, world, travel)
    shake = np.zeros((len(t_robot), 7))
    if wave:
        x = np.clip(t_robot / lead_in, 0, 1)
        swing = np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * 1.2 * t_robot)
        shake = np.outer(swing, [0.0, 0.1, 0.0, 0.1, 0.35, 0.2, 0.35])
    q_true, q_goal = np.empty((len(t_robot), 14)), np.empty((len(t_robot), 14))
    for arm, now, cmd in (("left", "left", "left_cmd"), ("right", "hand", "hand_cmd")):
        joints = ARM_SLICE[arm]
        q_true[:, joints] = solve_ik(kin, arm, poses[now]) + shake
        q_goal[:, joints] = solve_ik(kin, arm, poses[cmd]) + shake
    dq = np.asarray(np.gradient(q_true, 0.01, axis=0))
    kp = np.tile(STIFFNESS, 2)
    friction = np.tile(FRICTION, 2)
    rubbing = _friction(q_true, rng) + np.tile(DAMPING, 2) * dq
    # Friction, and a gravity feedforward that is not perfect.
    lag = (rubbing + rng.normal(0, 0.3, 14) * friction) / kp
    force, torque, openness = _at(trace, at, "force", "torque", "openness")
    grip = np.stack([np.full(len(at), BOLT_OPENNESS), openness], axis=1)
    contact = np.zeros((len(at), 14))
    z = poses["axis"][:, :3, 2]
    # Equal and opposite on the two hands, when the left one holds the bolt.
    for arm, sign in (("right", 1.0), ("left", -1.0))[: 2 if holding else 1]:
        screws = kin.screws(arm, q_true[:, ARM_SLICE[arm]])
        f, m = sign * force[:, None] * z, sign * torque[:, None] * z
        arm_at = poses["nut"][:, None, :3, 3] - screws.point
        contact[:, ARM_SLICE[arm]] = np.einsum("njk,nk->nj", screws.axis, m) + np.sum(
            screws.axis * np.cross(arm_at, f[:, None]), axis=2
        )
    free = gravity.torques(q_true, grip=grip) + rubbing
    tau = free + contact + rng.normal(size=free.shape) * noise.torque
    q = q_true - world.joint_zero + rng.normal(size=q_true.shape) * noise.joint
    arrival = np.maximum.accumulate(t_robot + np.abs(rng.normal(size=len(t_robot))) * noise.jitter)
    grip_force = np.stack(
        [np.full(len(at), 1.0), np.where(openness < GRASP_OPENNESS + 0.02, 1.0, 0.0)], 1
    )
    state = RobotStream(
        arrival,
        {
            "q": q,
            "dq": dq,
            "tau": tau,
            "grip": grip,
            "grip_dq": np.gradient(grip, 0.01, axis=0),
            "grip_tau": grip_force,
        },
    )
    command = RobotStream(
        arrival.copy(),
        {
            "q": q_goal + lag - world.joint_zero,
            "dq": np.asarray(np.gradient(q_goal, 0.01, axis=0)),
            "tau": gravity.torques(q_true, grip=grip),
            "kp": np.tile(kp, (len(at), 1)),
            "kd": np.tile(0.08 * kp, (len(at), 1)),
            "grip": grip,
        },
    )

    # OptiTrack at 120 Hz. The hands' true poses follow the joints, shake included.
    t_mocap = np.arange(0.0, lead_in + duration, 1 / 120.0)
    mocap_at = np.clip(t_mocap - lead_in, 0.0, duration - 1e-3)
    true = _poses(trace, mocap_at, world, travel)
    if wave:
        q_mocap = np.stack([np.interp(t_mocap, t_robot, q_true[:, j]) for j in range(14)], axis=1)
        moving = t_mocap < lead_in
        for arm, name in (("left", "left"), ("right", "hand")):
            shaken = kin.tcp(arm, q_mocap[moving][:, ARM_SLICE[arm]])
            change = shaken @ se3.inv(true[name][moving])
            true[name][moving] = shaken
            carried = "axis" if arm == "left" else "nut"
            if arm == "right" or holding:
                true[carried][moving] = change @ true[carried][moving]
    bodies = {
        "base": np.tile(se3.inv(world.base_marker), (len(t_mocap), 1, 1)),
        "left": true["left"] @ world.hand_marker["left"],
        "right": true["hand"] @ world.hand_marker["right"],
        "bolt": true["axis"] @ se3.inv(world.axis_in_bolt),
        "nut": true["nut"] @ world.nut_in_axis,
    }
    hidden = replace(noise, dropouts=noise.held_dropouts if holding else noise.dropouts)
    mocap = {
        name: _track(T, t_mocap, world, hidden if name == "bolt" else noise, rng)
        for name, T in bodies.items()
    }
    sim_t = lead_in + np.arange(len(trace["s"])) / SIM_HZ
    pick = slice(None, None, 10)
    names = ("s", "theta", "mode", "slip", "crossed", "force", "push", "held")
    names += ("bolt_slip", "bolt_s", "bolt_t")
    truth = {k: trace[k][pick] for k in names}
    truth |= {"t": sim_t[pick], "drops": trace["drops"] + lead_in, "delay": np.array(world.delay)}
    return RawRecording(meta, mocap, state, command, truth)


def make_trial(
    scenario: str,
    seed: int,
    world: World,
    kin: TcpKinematics,
    thread: ThreadConfig,
    noise: Noise | None = None,
    name: str | None = None,
    session: str = "synthetic",
    support: str = "still",
) -> RawRecording:
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
    if support not in SUPPORTS or (support == "fixture" and scenario in BOLT_SCENARIOS):
        raise ValueError(f"no {scenario!r} with the support {support!r}")
    rng = np.random.default_rng([seed, SCENARIOS.index(scenario)])
    trace = play_trial(scenario, rng, world, thread, support)
    meta = {
        "trial": name or f"{scenario}-{support}-{seed:03d}",
        "session": session,
        "batch": "A" if scenario == "free" else "C" if support == "fixture" else "D",
        "scenario": scenario,
        "support": support,
        "bolt_held_by": "fixture" if support == "fixture" else "left",
        "synthetic": True,
    }
    return record(trace, world, kin, rng, noise or Noise(), meta, GravityModel(), support)


def programme(trials: int) -> list[tuple[str, str]]:
    """(scenario, support) of so many trials: every scenario in turn, every support in turn."""
    out = []
    for i in range(trials):
        names = [s for s in SCENARIOS if s != "free"]
        scenario, turn = names[i % len(names)], i % len(names) + i // len(names)
        supports = SUPPORTS[:-1] if scenario in BOLT_SCENARIOS else SUPPORTS
        out.append((scenario, supports[turn % len(supports)]))
    return out


def make_hand_turned(
    world: World, thread: ThreadConfig, rng: np.random.Generator, noise: Noise, turns: float = 4.0
) -> tuple[RawRecording, RawRecording]:
    """The two recordings a thread calibration needs: the nut turned on by hand from
    flush, and the nut turned backwards on the bolt's end."""
    per_rad = thread.lead / (2 * np.pi)
    bolt = _random_pose(rng, np.pi, 0.5)

    def recording(
        name: str, s: np.ndarray, theta: np.ndarray, t: np.ndarray, off: float
    ) -> RawRecording:
        n = len(t)
        wobble = [
            off * np.sin(2 * np.pi * f * t + p)
            for f, p in zip((0.7, 0.9, 0.5, 0.8), rng.uniform(0, 6, 4), strict=True)
        ]
        nut = bolt @ _placed(
            s, theta, (0.05 * wobble[0], 0.05 * wobble[1]), (0.2 * wobble[2], 0.2 * wobble[3])
        )
        poses = {
            "bolt": np.tile(bolt @ se3.inv(world.axis_in_bolt), (n, 1, 1)),
            "nut": nut @ world.nut_in_axis,
        }
        mocap = {k: _track(T, t, world, noise, rng) for k, T in poses.items()}
        return RawRecording({"trial": name, "synthetic": True}, mocap)

    # On the thread, s = touch at the angle `phase`: go on from there to flush.
    flush = world.phase + (thread.nut_height - world.touch) / per_rad
    t = np.arange(0.0, 1.5 + turns * 2.0, 1 / 120.0)
    x = np.clip((t - 1.5) / (turns * 2.0), 0, 1)
    theta = flush + 2 * np.pi * turns * (x - 0.03 * np.sin(2 * np.pi * turns * 3 * x) / turns)
    threaded = recording("threaded", world.touch + per_rad * (theta - world.phase), theta, t, 1.0)
    t = np.arange(0.0, 8.0, 1 / 120.0)
    theta = world.phase + 1.0 - 2 * np.pi * 2.5 * np.clip((t - 0.5) / 7.0, 0, 1)
    ahead = (theta - world.phase) / (2 * np.pi)
    s = world.touch - world.climb * (1 - (ahead - np.floor(ahead)))
    return threaded, recording("touch", s, theta, t, 3.0)


def arm_calibration(world: World) -> Calibration:
    """What `scripts/optitrack.py static` would find, joint zeros not fitted: the arm model
    keeps the errors of world.joint_zero, as the robot's does today."""
    return Calibration(
        base_link_in_base_marker=world.base_marker,
        marker_in_tcp=dict(world.hand_marker),
        joint_offsets={arm: np.zeros(7) for arm in ARMS},
    )


# ----------------------------------------------------------------- scoring


def truth_at(rec: RawRecording, t: np.ndarray) -> dict[str, np.ndarray]:
    """The trial's truth at the processed times; before it starts there is no contact."""
    truth = rec.truth
    i = np.clip(np.searchsorted(truth["t"], t), 0, len(truth["t"]) - 1)
    out = {k: truth[k][i] for k in ("s", "theta", "slip", "crossed", "force")}
    out["mode"] = np.where(t < truth["t"][0], NO_CONTACT, truth["mode"][i]).astype(int)
    return out


@dataclass
class Score:
    confusion: np.ndarray  # (4, 4) samples, truth down, label across
    slip: np.ndarray  # slipping samples: flagged, all; samples flagged without slip, all of those
    drops: np.ndarray  # true, found within 0.1 s, reported
    feed: np.ndarray  # sums of squares [mm^2] over 100 ms while engaged: fitted, as measured; count
    outcomes: list[tuple[str, str, str]]  # trial, expected, got

    @classmethod
    def empty(cls) -> Score:
        return cls(np.zeros((4, 4), int), np.zeros(4, int), np.zeros(3, int), np.zeros(3), [])

    def add(self, rec: RawRecording, trial: Processed) -> None:
        d, hz = trial.data, 1.0 / np.median(np.diff(trial.data["t"]))
        truth, mode = truth_at(rec, d["t"]), d["mode"]
        seen = mode >= 0
        np.add.at(self.confusion, (truth["mode"][seen], mode[seen]), 1)
        slip = truth["slip"] > 0.5
        self.slip += [
            np.sum(slip & d["slip_turn"]),
            np.sum(slip),
            np.sum(~slip & d["slip_turn"]),
            np.sum(~slip),
        ]
        found = [e["t"] for e in trial.info["events"] if e["event"] == "drop"]
        drops = rec.truth["drops"]
        self.drops += [
            len(drops),
            sum(any(abs(a - b) < 0.1 for b in found) for a in drops),
            len(found),
        ]
        k = round(0.1 * hz)
        on = (truth["mode"] == ENGAGED) & (mode == ENGAGED)
        on = on[k:] & on[:-k]
        fed = truth["s"][k:] - truth["s"][:-k]
        for i, name in enumerate(("s", "s_raw")):
            self.feed[i] += np.nansum(((d[name][k:] - d[name][:-k]) - fed)[on] ** 2)
        self.feed[2] += np.sum(on)
        scenario = rec.meta["scenario"]
        if scenario in EXPECTED:
            self.outcomes.append((rec.trial, EXPECTED[scenario], trial.info["outcome"]))

    def describe(self) -> list[str]:
        c = self.confusion
        lines = [f"{'truth / label':>14}" + "".join(f"{m:>12}" for m in MODES) + f"{'recall':>9}"]
        for i, name in enumerate(MODES):
            share = c[i, i] / max(c[i].sum(), 1)
            lines.append(f"{name:>14}" + "".join(f"{v:>12}" for v in c[i]) + f"{share:>9.3f}")
        precision = np.diag(c) / np.maximum(c.sum(axis=0), 1)
        lines.append(f"{'precision':>14}" + "".join(f"{v:>12.3f}" for v in precision))
        right = sum(a == b for _, a, b in self.outcomes)
        lines.append(f"outcome right in {right} of {len(self.outcomes)} trials")
        lines += [f"  {name}: {a}, labelled {b}" for name, a, b in self.outcomes if a != b]
        lines.append(f"drops: {self.drops[1]} of {self.drops[0]} found, {self.drops[2]} reported")
        lines.append(
            f"slip while turning: {self.slip[0]} of {self.slip[1]} samples flagged, "
            f"false alarm {self.slip[2] / max(self.slip[3], 1):.2%}"
        )
        fitted, raw = np.sqrt(self.feed[:2] / max(self.feed[2], 1))
        lines.append(f"feed over 100 ms, rms error: {raw:.3f} mm measured, {fitted:.3f} mm fitted")
        return lines
