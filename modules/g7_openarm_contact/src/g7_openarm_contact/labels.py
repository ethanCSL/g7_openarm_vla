"""Step 5: contact mode, slip flags, events and outcome of a trial.

Per sample the evidence for each mode is a sum of log-likelihoods, and a
Viterbi pass picks the most likely sequence that only uses possible changes
(ALLOWED): a nut cannot be on the thread without having touched the bolt.

    no contact   not deeper than the thread start; hand on its command
    face         resting on the end face or the thread start; turning feeds nothing
    engaged      on the helix: turning by dtheta feeds lead / (2 pi) dtheta
    jammed       standing still although the hand is commanded to turn it

The feed is judged by the lead ratio, the slope of s over theta divided by
lead / (2 pi): 1 on the thread, 0 while spinning. This is the lead error
e = ds - lead / (2 pi) dtheta over a window as long as needed. In 100 ms at
60 deg/s an M16 nut feeds 0.03 mm, less than OptiTrack resolves and less than the
axial play of the thread, so a fixed 100 ms window cannot tell the two apart. The
shortest window that measures the ratio to lead_std_target is taken instead,
sample by sample; for M16 that is roughly a quarter turn.

With a thread calibration that knows the helix and the touch depth, both also
count at rest: the distance to the nearest thread, and being deeper than a nut
that has not caught can be.

Every position is the nut's against the bolt, so it does not matter whether the
bolt stands still. When a gripper holds it the bolt can move in there: that is
flagged (bolt_turn, bolt_slide, bolt_tilt) and is no contact mode of its own.
Rubber pads often give way before the hands have wound up far, so a nut that
stands still while one of the grippers turns around its part counts as jammed at
less wind-up (slip_windup_deg) than one with both grippers holding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from g7_openarm_optitrack import se3

from .config import ContactConfig
from .holding import Hold, since
from .signals import RobotSignals
from .smoothing import local_line, local_ratio, robust_sigma, runs
from .thread import NutPose, ThreadCalibration

MODES = ("no_contact", "face", "engaged", "jammed")
NO_CONTACT, FACE, ENGAGED, JAMMED = range(4)
INVALID = -1
ALLOWED = np.array(
    # to: none face engaged jammed
    [[1, 1, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1]],
    dtype=bool,
)

PLAY_STEP = 1.5  # slope a unit step half way adds, times the span it is taken over
ANY_RATIO = 1.5  # spread of the lead ratio when nothing ties the feed to the turning
STEP_RATIO = 5.0
AIR_MM = 20.0  # stretch in front of the bolt a nut in the air is spread over
PRESS_RANGE_MM = 40.0  # lags of a hand in contact spread over about this much
COST_CAP = 12.0  # nats one kind of evidence can weigh, so one bad signal cannot decide alone
SMOOTH_S = 0.05  # half window of the positions the labels look at
RATE_S = 0.10  # half window of the rotation rates
DROP_S = 0.05  # half of the time a drop may take
MIN_DROP_GAP_S = 0.3
MIN_SLIP_GAP_S = 0.3
GRASP_SETTLE_S = 0.15
REWRIST_DEG = 10.0
LOST_MM = 20.0  # the nut left the bolt, or the bolt its gripper: this far away
CARRIED_MM = 10.0  # ... and still where it was in the hand: it sticks to a pad
MIN_SLIP_S = 0.05
MIN_CROSS_S = 0.2
FAST_TURN = 15.0  # deg/s, the nut clearly turns


@dataclass
class Labels:
    mode: np.ndarray  # (N,) int8, INVALID where the nut or bolt is not tracked
    confidence: np.ndarray  # (N,) posterior probability of the chosen mode
    slip_turn: np.ndarray  # (N,) bool
    slip_axial: np.ndarray  # (N,) bool
    cross_thread: np.ndarray  # (N,) bool
    spinning: np.ndarray  # (N,) bool: turning on the face without feed
    bolt_turn: np.ndarray  # (N,) bool: the bolt turns in the left gripper
    bolt_slide: np.ndarray  # (N,) bool: ... slides along its axis
    bolt_tilt: np.ndarray  # (N,) bool: ... tilts
    grasped: np.ndarray  # (N,) bool, the right gripper holds the nut
    lead_ratio: np.ndarray  # (N,) 1 on the thread, 0 spinning; NaN when not turning
    lead_ratio_std: np.ndarray  # (N,)
    helix_error: np.ndarray  # (N,) [mm]
    s: np.ndarray  # (N,) smoothed [mm]
    events: list[dict] = field(default_factory=list)
    # More (N,) flags of one kind of task.
    extra: dict[str, np.ndarray] = field(default_factory=dict)


def lead_ratio(s: np.ndarray, theta: np.ndarray, hz: float, cfg: ContactConfig) -> tuple:
    """Feed per turn over the lead, its standard deviation, from the shortest window that will do.

    Two errors: OptiTrack noise, which averages out over samples, and the nut moving to the
    other side of its axial play, which only a larger turn makes small.
    """
    per_rad = cfg.thread.lead / (2 * np.pi)
    play = PLAY_STEP * cfg.thread.axial_play / np.sqrt(12.0)
    noise = max(robust_sigma(s - local_line(s, int(SMOOTH_S * hz), hz)[0]), 0.01)
    ratio, std = np.full(len(s), np.nan), np.full(len(s), np.inf)
    for half_s in cfg.labels.lead_half_windows:
        half = round(half_s * hz)
        slope, sxx = local_ratio(theta, s, half)
        with np.errstate(divide="ignore"):
            turned = np.sqrt(12.0 * sxx / (2 * half + 1))  # span of theta in the window
            new = np.hypot(noise / np.sqrt(sxx), play / turned) / per_rad
        take = (std > cfg.labels.lead_std_target) & (new < std) & np.isfinite(slope)
        ratio[take], std[take] = slope[take] / per_rad, new[take]
    known = std < 3.0
    return np.where(known, ratio, np.nan), std


def over(x: np.ndarray, limit: float, sigma: float) -> np.ndarray:
    """Cost of ``x`` lying above ``limit``."""
    return 0.5 * (np.maximum(np.nan_to_num(x - limit, nan=0.0), 0.0) / sigma) ** 2


def gauss(x: np.ndarray, mean: float, sigma: np.ndarray | float) -> np.ndarray:
    return 0.5 * ((x - mean) / sigma) ** 2 + np.log(sigma * np.sqrt(2 * np.pi))


class Evidence:
    """(N, 4) negative log-likelihoods per sample, summed over the kinds of evidence."""

    def __init__(self, n: int) -> None:
        self.costs = np.zeros((n, 4))

    def add(self, columns: dict[int, np.ndarray | float], where: np.ndarray | None = None) -> None:
        """One kind of evidence, mode -> cost, 0 for the modes left out; capped at COST_CAP."""
        term = np.zeros_like(self.costs)
        for mode, cost in columns.items():
            term[:, mode] = cost
        term -= term.min(axis=1, keepdims=True)
        term = np.minimum(term, COST_CAP)
        if where is not None:
            term[~where] = 0.0
        self.costs += term


def mode_costs(
    nut: NutPose,
    s: np.ndarray,
    helix_error: np.ndarray,
    ratio: np.ndarray,
    ratio_std: np.ndarray,
    rate: np.ndarray,
    robot: RobotSignals | None,
    torque: np.ndarray | None,
    grasped: np.ndarray,
    slipping: np.ndarray,
    touch: tuple[float, float] | None,
    cfg: ContactConfig,
) -> np.ndarray:
    """(N, 4) negative log-likelihood per sample, each kind of evidence capped at COST_CAP.

    ``grasped``: the right gripper holds the nut. ``slipping``: the nut or the bolt turns in
    its gripper."""
    L, pitch = cfg.labels, cfg.thread.pitch
    evidence = Evidence(len(s))
    add = evidence.add

    # Beside the bolt, not on its axis: nothing below can hold.
    off = np.linalg.norm(nut.lateral, axis=1)
    beside = np.nan_to_num(off) > cfg.thread.major / 2
    add({FACE: COST_CAP, ENGAGED: COST_CAP, JAMMED: COST_CAP}, beside)
    loose = over(off, cfg.thread.radial_play, L.lateral_sigma)
    add({ENGAGED: loose}, ~beside)

    # Depth: without the thread the nut stops at the thread start. A nut in the air can be
    # anywhere in front of the bolt, so one found just there is most likely resting on it.
    if touch is not None:
        air = np.log(AIR_MM / (touch[1] - touch[0] + 2 * L.s_sigma))
        above, deep = over(-s, -touch[0], L.s_sigma), over(s, touch[1], L.s_sigma)
        add(
            {
                NO_CONTACT: air + over(s, touch[0], L.s_sigma),
                FACE: above + deep,
                ENGAGED: over(-s, -touch[1], L.s_sigma),
                JAMMED: above,
            },
            ~beside,
        )

    # On a thread: the distance to the nearest helix is small, anywhere else it is anything.
    # A nut can jam on the thread, or beside it when it went on crooked.
    on_helix = np.hypot(cfg.thread.axial_play / np.sqrt(12.0), L.s_sigma)
    anywhere = np.log(pitch)
    known = np.isfinite(helix_error) & ~beside
    near = gauss(np.nan_to_num(helix_error), 0.0, on_helix)
    add(
        {
            ENGAGED: near,
            NO_CONTACT: anywhere,
            FACE: anywhere,
            JAMMED: np.minimum(near, anywhere),
        },
        known,
    )

    # Feed per turn. Turning backwards on the thread start climbs it: any ratio up to 1.
    known = np.isfinite(ratio) & ~beside
    r, sd = np.nan_to_num(ratio), np.hypot(np.where(known, ratio_std, 1.0), L.lead_sigma)
    # A window over a drop, or over the way back up, holds a step: any slope at all.
    step = gauss(r, 0.0, STEP_RATIO) + 1.0
    any_ratio = np.minimum(gauss(r, 0.5, np.hypot(sd, ANY_RATIO)), step)
    spinning = np.where(rate < 0, gauss(r, 0.5, np.hypot(sd, 0.4)), gauss(r, 0.0, sd))
    spinning = np.minimum(spinning, step)
    add(
        {ENGAGED: gauss(r, 1.0, sd), FACE: spinning, NO_CONTACT: any_ratio, JAMMED: any_ratio},
        known,
    )

    # Axes in line.
    tilted = over(nut.tilt_deg, cfg.thread.engaged_tilt, 0.5)
    add({ENGAGED: tilted}, np.isfinite(nut.tilt_deg))

    # The hand's lag behind its command, while it holds the nut.
    standing = over(np.abs(rate), L.stall_rate, L.stall_rate / 2)
    if robot is None:
        add({JAMMED: COST_CAP})
    else:
        # Friction alone makes a moving hand lag: a lag counts from what free motion showed.
        held = grasped & np.isfinite(robot.press) & np.isfinite(robot.windup)
        lag = np.nan_to_num(robot.press)
        unpressed = gauss(lag, 0.0, max(L.press_sigma, robot.free_press / 1.64))
        pressed = np.log(PRESS_RANGE_MM)
        add({NO_CONTACT: unpressed, FACE: pressed, ENGAGED: pressed, JAMMED: pressed}, held)
        blocked = np.abs(robot.windup)
        limit = np.where(
            slipping, L.slip_windup_deg, L.windup_free_deg if robot.friction_off else L.windup_deg
        )
        limit = np.maximum(limit, robot.free_windup)
        # A nut that turns is not stuck, however far a hand in a hurry is ahead of it.
        free = np.where(np.abs(rate) > L.stall_rate, 0.0, over(blocked, limit, L.windup_sigma))
        stuck = over(-blocked, -limit, L.windup_sigma) + standing
        add({NO_CONTACT: free, FACE: free, ENGAGED: free, JAMMED: stuck}, held)
        add({JAMMED: COST_CAP}, ~held)
    if torque is not None and cfg.signals.use_torque:
        size = np.sqrt(np.nanmean(torque**2, axis=1))
        add({NO_CONTACT: over(size, cfg.signals.torque_sigma, 1.0)}, np.isfinite(size))
    return evidence.costs


def decode(costs: np.ndarray, valid: np.ndarray, hz: float, cfg: ContactConfig) -> tuple:
    """Most likely mode sequence and its posterior probability, per stretch of valid samples."""
    n = len(costs)
    mode, confidence = np.full(n, INVALID, dtype=np.int8), np.zeros(n)
    change = np.where(ALLOWED, cfg.labels.switch_cost, np.inf)
    np.fill_diagonal(change, 0.0)
    weight = min(cfg.labels.evidence_rate / hz, 1.0)
    for start, stop in runs(valid):
        e = costs[start:stop] * weight
        m = stop - start
        best, back = e[0].copy(), np.zeros((m, 4), dtype=np.int8)
        forward = [-e[0]]
        for i in range(1, m):
            step = best[:, None] + change
            back[i] = np.argmin(step, axis=0)
            best = step[back[i], np.arange(4)] + e[i]
            f = np.logaddexp.reduce(forward[-1][:, None] - change, axis=0) - e[i]
            forward.append(f - f.max())
        path = np.empty(m, dtype=np.int8)
        path[-1] = np.argmin(best)
        backward = np.zeros(4)
        for i in range(m - 1, -1, -1):
            if i < m - 1:
                path[i] = back[i + 1][path[i + 1]]
                backward = np.logaddexp.reduce(
                    backward[None, :] - e[i + 1][None, :] - change, axis=1
                )
                backward -= backward.max()
            post = forward[i] + backward
            confidence[start + i] = np.exp(post[path[i]] - np.logaddexp.reduce(post))
        mode[start:stop] = path
    return mode, confidence


def lasting(mask: np.ndarray, samples: int) -> np.ndarray:
    out = np.zeros(len(mask), dtype=bool)
    for start, stop in runs(mask):
        out[start:stop] = stop - start >= samples
    return out


def grasp_state(openness: np.ndarray, reference: np.ndarray, margin: float) -> np.ndarray:
    """(N,) True while a gripper is as closed as during the samples ``reference``, when it
    held its part."""
    then = openness[reference]
    grasp = float(np.nanmedian(then)) if np.any(np.isfinite(then)) else np.nan
    return np.nan_to_num(openness, nan=np.inf) < grasp + margin


def slips(moved: np.ndarray, grasped: np.ndarray, hz: float, cfg: ContactConfig) -> tuple:
    """Turning about its axis, sliding along it and tilting of a part in the gripper around it,
    from its motion in there (holding.since), over slip_window: three (N,) bool."""
    settle, half = int(GRASP_SETTLE_S * hz), max(round(cfg.labels.slip_window * hz / 2), 1)
    least, L = max(int(MIN_SLIP_S * hz), 1), cfg.labels
    out = np.zeros((3, len(grasped)), dtype=bool)
    for start, stop in runs(grasped):
        a, b = start + (settle if start else 0), stop - settle
        if b - a < 2 * half + 1:
            continue
        step = np.nan_to_num(local_line(moved[a:b], half, hz)[1]) * L.slip_window
        out[0, a:b] = np.abs(step[:, 5]) > L.slip_deg
        out[1, a:b] = np.abs(step[:, 2]) > L.slip_mm
        out[2, a:b] = np.linalg.norm(step[:, 3:5], axis=1) > L.slip_deg
    return tuple(lasting(flag, least) for flag in out)


def label(
    t: np.ndarray,
    nut: NutPose,
    valid: np.ndarray,
    T_hand: np.ndarray | None,
    T_nut_axis: np.ndarray,
    grasped: np.ndarray,
    hold: Hold,
    robot: RobotSignals | None,
    torque: np.ndarray | None,
    thread_cal: ThreadCalibration,
    cfg: ContactConfig,
) -> Labels:
    hz, L = cfg.sync.hz, cfg.labels
    s, _ = local_line(nut.s, int(SMOOTH_S * hz), hz)
    rate = np.degrees(local_line(nut.theta, int(RATE_S * hz), hz)[1])
    rate = np.nan_to_num(rate)
    s = np.where(np.isfinite(s), s, nut.s)
    ratio, ratio_std = lead_ratio(nut.s, nut.theta, hz, cfg)
    helix_error = thread_cal.helix_error(s, nut.theta, cfg.thread.pitch)
    slip_turn = slip_axial = bolt_turn = bolt_slide = bolt_tilt = np.zeros(len(t), dtype=bool)
    if T_hand is not None:
        slip_turn, slip_axial, _ = slips(
            since(se3.inv(T_hand) @ T_nut_axis, grasped), grasped, hz, cfg
        )
    if hold.by == "left":
        bolt_turn, bolt_slide, bolt_tilt = slips(hold.moved, hold.closed, hz, cfg)
    costs = mode_costs(
        nut,
        s,
        helix_error,
        ratio,
        ratio_std,
        rate,
        robot,
        torque,
        grasped,
        slip_turn | bolt_turn,
        thread_cal.touch,
        cfg,
    )
    mode, confidence = decode(costs, valid, hz, cfg)
    touching = (mode == FACE) | (mode == ENGAGED) | (mode == JAMMED)
    tilt = local_line(nut.tilt_deg, int(SMOOTH_S * hz), hz)[0]
    crossed = lasting(touching & (np.nan_to_num(tilt) > L.cross_tilt), int(MIN_CROSS_S * hz))
    # Tilted on the end face is only a bad approach; with the hand blocked it is cross-threaded.
    for start, stop in runs(crossed):
        crossed[start:stop] = np.any(mode[start:stop] == JAMMED)
    out = Labels(
        mode=mode,
        confidence=confidence,
        slip_turn=slip_turn & valid,
        slip_axial=slip_axial & valid,
        cross_thread=crossed,
        spinning=(mode == FACE) & (np.abs(rate) > FAST_TURN),
        bolt_turn=bolt_turn & valid,
        bolt_slide=bolt_slide & valid,
        bolt_tilt=bolt_tilt & valid,
        grasped=grasped,
        lead_ratio=ratio,
        lead_ratio_std=ratio_std,
        helix_error=helix_error,
        s=s,
    )
    out.events = find_events(t, nut, out, rate, T_hand, T_nut_axis, hold, cfg)
    return out


def bolt_gone(hold: Hold) -> np.ndarray:
    """(N,) True where the bolt is out of the left gripper that held it."""
    if hold.by != "left":
        return np.zeros(len(hold.moved), dtype=bool)
    return np.linalg.norm(np.nan_to_num(hold.moved[:, :3]), axis=1) > LOST_MM


def on_thread(mode: np.ndarray) -> list[np.ndarray]:
    """Samples of every stay on the thread (engaged, or jammed after having been engaged).
    A tracking dropout in between does not end it."""
    seen = np.flatnonzero(mode != INVALID)
    on = (mode[seen] == ENGAGED) | (mode[seen] == JAMMED)
    return [seen[a:b] for a, b in runs(on) if np.any(mode[seen[a:b]] == ENGAGED)]


def find_events(
    t: np.ndarray,
    nut: NutPose,
    labels: Labels,
    rate: np.ndarray,
    T_hand: np.ndarray | None,
    T_nut_axis: np.ndarray,
    hold: Hold,
    cfg: ContactConfig,
) -> list[dict]:
    hz, mode = cfg.sync.hz, labels.mode
    found = common_events(t, labels, T_hand, T_nut_axis, hold)
    for index in on_thread(mode):
        found.append((t[index[0]], "engaged"))
        far = np.flatnonzero(
            np.degrees(nut.theta[index] - nut.theta[index[0]]) >= cfg.labels.confirm_deg
        )
        if len(far):
            found.append((t[index[far[0]]], "engaged_confirmed"))

    # A drop: the thread starts pass each other while turning backwards and the nut falls in.
    k = max(int(DROP_S * hz), 1)
    s = np.where(np.isfinite(nut.s), nut.s, np.nan)
    side = max(k // 2, 1)
    before, after = local_mean(s, -k - side, -k + side), local_mean(s, k - side, k + side)
    step = np.nan_to_num(after - before, nan=0.0)
    backwards = local_mean(np.where(np.isfinite(nut.theta), rate, np.nan), -2 * k, 0) < -FAST_TURN
    near = np.isin(mode, (FACE, ENGAGED)) & backwards
    last = -np.inf
    for start, stop in runs(near & (step > cfg.labels.drop_mm)):
        i = start + int(np.argmax(step[start:stop]))
        if t[i] - last > MIN_DROP_GAP_S:
            found.append((t[i], "drop"))
            last = t[i]
    return listed(found)


def listed(found: list[tuple[float, str]]) -> list[dict]:
    return [{"t": float(time), "event": name} for time, name in sorted(found)]


def common_events(
    t: np.ndarray,
    labels: Labels,
    T_hand: np.ndarray | None,
    T_nut_axis: np.ndarray,
    hold: Hold,
) -> list[tuple[float, str]]:
    """Of every kind of task: the first contact, jams, and what happens in the grippers."""
    mode, grasped = labels.mode, labels.grasped
    found: list[tuple[float, str]] = []
    if np.any(mode > NO_CONTACT):
        found.append((t[np.argmax(mode > NO_CONTACT)], "contact"))
    found += [
        (t[start], "jam")
        for start, _ in runs(mode == JAMMED)
        if start == 0 or mode[start - 1] != INVALID
    ]
    last = -np.inf
    for start, stop in runs(labels.bolt_turn | labels.bolt_slide | labels.bolt_tilt):
        if t[start] - last > MIN_SLIP_GAP_S:
            found.append((t[start], "bolt_slip"))
        last = t[stop - 1]
    if np.any(gone := bolt_gone(hold)):
        found.append((t[np.argmax(gone)], "bolt_lost"))

    opened = runs(~grasped)
    for start, stop in opened:
        if start:
            found.append((t[start], "release"))
        if stop < len(t):
            found.append((t[stop], "regrasp"))
        if T_hand is not None and start:
            turn = hand_turn(T_hand[start:stop], T_nut_axis[start:stop])
            if len(turn) and np.nanmin(turn) < -REWRIST_DEG:
                found.append((t[start + int(np.argmax(turn < -REWRIST_DEG))], "rewrist"))
    return found


def local_mean(x: np.ndarray, low: int, high: int) -> np.ndarray:
    """Mean of x[i + low .. i + high], ignoring NaN; NaN where nothing is there."""
    n, i = len(x), np.arange(len(x))
    ok = np.isfinite(x)
    total = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    count = np.concatenate([[0], np.cumsum(ok)])
    a, b = np.clip(i + low, 0, n), np.clip(i + high + 1, 0, n)
    b = np.maximum(a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total[b] - total[a]) / (count[b] - count[a])


def hand_turn(T_hand: np.ndarray, T_nut_axis: np.ndarray) -> np.ndarray:
    """How far the hand has turned about the nut's axis since the first sample [deg]."""
    rel = se3.inv(T_nut_axis) @ T_hand
    ok = np.flatnonzero(np.all(np.isfinite(rel.reshape(len(rel), 16)), axis=1))
    out = np.full(len(rel), np.nan)
    if len(ok):
        out[ok] = np.degrees(se3.rotation_vectors(rel[ok] @ se3.inv(rel[ok[0]]))[:, 2])
    return out


def outcome(
    t: np.ndarray,
    nut: NutPose,
    labels: Labels,
    T_hand: np.ndarray | None,
    T_nut_axis: np.ndarray,
    hold: Hold,
    cfg: ContactConfig,
) -> dict:
    """Result class and stage reached. A success is the plan's acceptance test as far as
    OptiTrack can see it: a net turn on the thread, feed after at least one new grasp, and at
    the end the nut still on the thread and the bolt still in what holds it. Damage and a
    smooth way back off are for the eye."""
    mode, hz = labels.mode, cfg.sync.hz
    seen = mode != INVALID
    on = mode == ENGAGED
    turned = np.zeros(len(t))
    for index in on_thread(mode):
        turned[index[1:]] = np.diff(nut.theta[index]) / (2 * np.pi)
    net = np.cumsum(turned)
    regrasps = [e["t"] for e in labels.events if e["event"] == "regrasp"]
    after = 0.0
    if regrasps:
        # The first new grasp that followed some time on the thread.
        useful = [r for r in regrasps if np.any(on & (t < r))]
        after = float(net[-1] - net[np.searchsorted(t, useful[0])]) if useful else 0.0
    last = mode[seen][-int(0.3 * hz) :] if np.any(seen) else np.array([INVALID])
    ends_on = np.mean(last == ENGAGED) > 0.5
    names = {e["event"] for e in labels.events}
    stages = {
        "contact": "contact" in names,
        "engaged": "engaged_confirmed" in names,
        "one_turn": bool(net[-1] >= cfg.labels.success_turns) if len(net) else False,
        "feed_after_regrasp": bool(after > cfg.labels.confirm_deg / 360.0),
        "on_thread_at_end": bool(ends_on),
        "bolt_held_at_end": bolt_held_at_end(hold, hz),
    }
    left = left_behind(nut, labels, T_hand, T_nut_axis)
    if all(stages.values()):
        result = "success"
    elif not stages["bolt_held_at_end"]:
        result = "bolt_dropped"
    elif np.any(labels.cross_thread):
        result = "cross_thread"
    elif left:
        result = left
    elif np.count_nonzero(mode == JAMMED) > 0.3 * hz:
        result = "jam"
    elif not stages["engaged"]:
        result = "never_engaged"
    else:
        result = "incomplete"
    return {
        "outcome": result,
        "stages": stages,
        "turns": float(net[-1]) if len(net) else 0.0,
        "bolt_shift": bolt_shift(hold),
    }


def bolt_held_at_end(hold: Hold, hz: float) -> bool:
    there = np.isfinite(hold.moved[:, 0])
    gone = bolt_gone(hold)[there][-int(0.3 * hz) :] if np.any(there) else np.zeros(1)
    return not np.mean(gone) > 0.5


def left_behind(
    nut: NutPose, labels: Labels, T_hand: np.ndarray | None, T_nut_axis: np.ndarray
) -> str | None:
    """Whether the nut left the bolt with the gripper open: carried by a pad, or fallen."""
    seen = labels.mode != INVALID
    away = seen & ((np.linalg.norm(nut.lateral, axis=1) > LOST_MM) | (nut.s < -LOST_MM))
    lost = away & ~labels.grasped
    if not np.any(lost):
        return None
    if T_hand is not None:
        at = (se3.inv(T_hand) @ T_nut_axis)[:, :3, 3] * 1e3
        off = np.linalg.norm(at - np.nanmedian(at[labels.grasped], axis=0), axis=1)
        if np.nanmedian(off[lost]) < CARRIED_MM:
            return "stuck_to_pad"
    return "dropped"


def bolt_shift(hold: Hold) -> dict[str, float]:
    """The most the bolt slid, turned and tilted in what holds it while it was in there."""
    there = np.all(np.isfinite(hold.moved), axis=1) & ~bolt_gone(hold) & hold.closed
    if not np.any(there):
        return {}
    m = np.abs(hold.moved[there])
    tilt = np.linalg.norm(m[:, 3:5], axis=1)
    # Short of the largest value: OptiTrack noise has outliers.
    slid, turned, tilted = (float(np.percentile(x, 98)) for x in (m[:, 2], m[:, 5], tilt))
    return {"slid_mm": slid, "turned_deg": turned, "tilted_deg": tilted}
