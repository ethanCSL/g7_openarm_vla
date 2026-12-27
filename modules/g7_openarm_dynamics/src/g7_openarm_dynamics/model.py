"""The contact model as a policy, a planner or a safety layer uses it: see window.py for what goes
in and out.

    model = ContactModel.load("m_theta.pt", device="cuda")
    reading = model.read(window)
    ahead = model.ahead(window, q_cmd, grip_cmd)      # up to model.horizon ticks
    later = model.advance(window, q_cmd, grip_cmd)    # the window then, to go on from there

Only numpy and torch are needed, so it runs in Isaac Lab's Python and on the robot alike.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .frames import Arms, placed, scatter_turned, times, turned, upright, wrapped
from .inputs import Setup, look, plan
from .network import Ensemble, Said
from .window import MODES, Ahead, Reading, Window

FORMAT = 2
KNEE = 4.0  # of the inputs, in units of the training data's scatter: larger ones are squeezed


@dataclass(frozen=True)
class Settings:
    """The network's shape."""

    members: int = 5
    history: int = 50
    horizon: int = 10
    width: int = 64
    features: int = 64
    hidden: int = 128
    layers: int = 5


@dataclass
class About:
    """Where a model comes from; carried along, not used."""

    task: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)


class Scales(nn.Module):
    """Mean and scatter of the training data, and what "in doubt" is measured by."""

    history_mean: Tensor
    history_sd: Tensor
    planned_mean: Tensor
    planned_sd: Tensor
    mode_shift: Tensor  # logits: how often a mode was drawn against how often it is
    place_sd: Tensor
    parts_sd: Tensor
    robot_sd: Tensor
    doubt_read: Tensor
    doubt_ahead: Tensor

    def __init__(self, inputs: int, planned: int, joints: int, horizon: int) -> None:
        super().__init__()
        zeros = {
            "history_mean": (inputs,),
            "planned_mean": (planned,),
            "mode_shift": (len(MODES),),
        }
        ones: dict[str, tuple[int, ...]] = {
            "history_sd": (inputs,),
            "planned_sd": (planned,),
            "place_sd": (6,),
            "parts_sd": (horizon, 12),
            "robot_sd": (horizon, 3 * joints),
            "doubt_read": (),
            "doubt_ahead": (horizon,),
        }
        for name, shape in zeros.items():
            self.register_buffer(name, torch.zeros(shape))
        for name, size in ones.items():
            self.register_buffer(name, torch.ones(size))


class ContactModel(nn.Module):
    hz = 100.0
    modes = MODES

    def __init__(self, arms: Arms, setup: Setup, settings: Settings, about: About) -> None:
        super().__init__()
        self.arms, self.setup, self.settings, self.about = arms, setup, settings, about
        joints = len(setup.joints)
        inputs, planned = _sizes(arms, setup)
        self.scales = Scales(inputs, planned, joints, settings.horizon)
        self.net = Ensemble(
            settings.members,
            inputs,
            planned,
            joints,
            settings.width,
            settings.features,
            settings.hidden,
            settings.layers,
        )

    @property
    def history(self) -> int:
        return self.settings.history

    @property
    def horizon(self) -> int:
        return self.settings.horizon

    @property
    def members(self) -> int:
        return self.settings.members

    @property
    def holder(self) -> str:
        return self.setup.holder

    @property
    def task(self) -> str:
        return self.about.task

    # ------------------------------------------------------------ files

    def save(self, path: str | Path) -> None:
        head = {"format": FORMAT, "setup": asdict(self.setup), "settings": asdict(self.settings)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        torch.save({"head": json.dumps(head | {"about": asdict(self.about)}), "state": state}, path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> ContactModel:
        data = torch.load(path, map_location=device, weights_only=True)
        head = json.loads(data["head"])
        if head["format"] != FORMAT:
            raise ValueError(f"{path}: made by another version ({head['format']}, not {FORMAT})")
        setup, settings = head["setup"], head["settings"]
        model = cls(
            Arms(),
            Setup(**setup | {"groups": tuple(setup["groups"])}),
            Settings(**settings),
            About(**head["about"]),
        )
        model.load_state_dict(data["state"])
        return model.to(device).eval()

    def level(self, w: Window) -> tuple[Window, Tensor]:
        """With the fixed part's frame turned the way this model wants it, and by how many deg."""
        if not self.setup.level:
            return w, w.q.new_zeros(len(w.q))
        R = w.axis[:, :3, :3]
        if self.setup.holder != "fixture":
            R = times(self.arms(w.q[:, -1], [self.setup.hands[1]])[0][:, 0], R)
        by = upright(R)
        turn, one = torch.deg2rad(by), torch.ones_like(by)
        cos, sin, zero = torch.cos(turn), torch.sin(turn), torch.zeros_like(by)
        rows = [cos, -sin, zero, zero, sin, cos, zero, zero, zero, zero, one, zero]
        about = torch.stack([*rows, zero, zero, zero, one], -1).reshape(-1, 4, 4)
        return replace(w, axis=times(w.axis, about)), by

    # ------------------------------------------------------------ for training

    def prepared(self, window: Window, q_cmd: Tensor, grip_cmd: Tensor) -> tuple[Tensor, ...]:
        """What the members are fed for a level window, (N, H, F), (N, K, G), (N, 6), (N, K, 6 +
        2 J), and the coordinates by kinematics (N, 6) that their answers are counted from."""
        s, k = self.scales, q_cmd.shape[1]
        seen = look(self.arms, window, self.setup)
        planned, carried = plan(self.arms, window, seen, q_cmd, grip_cmd, self.setup)
        joints = 2 * len(self.setup.joints)
        carried = carried / torch.cat([s.parts_sd[:k, :6], s.robot_sd[:k, :joints]], -1)
        return *self.scaled(seen.history, planned, seen.now), carried, seen.now

    def scaled(
        self, history: Tensor, planned: Tensor, now: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        s = self.scales
        if self.setup.level:  # the turn is counted from here
            now = torch.cat([now[:, :5], torch.zeros_like(now[:, 5:])], -1)
        return (
            _squeezed((history - s.history_mean) / s.history_sd),
            _squeezed((planned - s.planned_mean) / s.planned_sd),
            torch.asinh(now / now.new_tensor([5.0, 5.0, 5.0, 3.0, 3.0, 60.0])),
        )

    # ------------------------------------------------------------ in use

    @torch.no_grad()
    def read(self, window: Window) -> Reading:
        """Features are the first member's: every member has made up its own."""
        w, back = self._taken(window)
        w, by = self.level(w)
        seen = look(self.arms, w, self.setup)
        empty = seen.now.new_zeros(len(seen.now), 0, len(self.scales.planned_mean))
        history, _, _ = self.scaled(seen.history, empty, seen.now)
        said = self.net.read(history)
        logits, place = said.mode - self.scales.mode_shift, said.place
        apart = _spread(place)
        unit = self.scales.place_sd
        return Reading(
            features=back(said.features[0]),
            mode=back(logits.softmax(-1).mean(0)),
            slip=back(said.slip.sigmoid().mean(0)),
            pose=back(wrapped(placed(seen.now + place.mean(0) * unit, -by))),
            pose_sd=back(
                scatter_turned(torch.sqrt(said.place_v.exp().mean(0) + apart) * unit, -by)
            ),
            doubt=back(self._doubt_read(logits, place)),
        )

    @torch.no_grad()
    def ahead(
        self, window: Window, q_cmd: Any, grip_cmd: Any, dq_cmd: Any = None, tau_cmd: Any = None
    ) -> Ahead:
        """``q_cmd`` (N, K, 14), ``grip_cmd`` (N, K, 2): row j is sent j + 1 ticks after the
        window's newest command. ``dq_cmd`` is not used, it follows from ``q_cmd``; ``tau_cmd`` is
        only needed for ``tau``, without it the newest feedforward stays."""
        w, back = self._taken(window)
        q_cmd, grip_cmd = self._tensor(q_cmd), self._tensor(grip_cmd)
        k = q_cmd.shape[1]
        if not 0 < k <= self.horizon:
            raise ValueError(f"{k} ticks ahead, this model knows 1 to {self.horizon}")
        level, by = self.level(w)
        *fed, _ = self.prepared(level, q_cmd, grip_cmd)
        said, s = self.net(*fed), self.scales
        parts = said.parts
        spread = torch.exp(0.5 * said.parts_v) * s.parts_sd[:k]
        robot = said.robot * s.robot_sd[:k]
        way, speed, extra = robot.chunk(3, -1)
        some = self.setup.joints

        def joints(rest: Tensor, values: Tensor) -> Tensor:
            out = rest.expand(self.members, -1, k, -1).clone()
            out[..., some] = values
            return out

        feedforward = w.tau_cmd[:, -1:] if tau_cmd is None else self._tensor(tau_cmd)
        doubt = _doubt_ahead(said) / s.doubt_ahead[:k]
        parts, by = parts * s.parts_sd[:k], -by[:, None]
        return Ahead(
            pose=back(turned(parts[..., :6], by)),
            pose_sd=back(scatter_turned(spread[..., :6], by)),
            load=back(turned(parts[..., 6:], by)),
            load_sd=back(scatter_turned(spread[..., 6:], by)),
            q=back(joints(w.q[:, -1:], w.q[:, -1:, some] + way)),
            dq=back(joints(torch.zeros_like(w.dq[:, -1:]), speed)),
            tau=back(joints(feedforward, feedforward[..., some] + extra)),
            doubt=back(doubt),
        )

    @torch.no_grad()
    def advance(
        self,
        window: Window,
        q_cmd: Any,
        grip_cmd: Any,
        dq_cmd: Any = None,
        tau_cmd: Any = None,
        member: int | None = None,
    ) -> Window:
        """The window K ticks later, as ``member`` expects it, or all of them on average."""
        out = self.ahead(window, q_cmd, grip_cmd, dq_cmd, tau_cmd)
        w, back = self._taken(window)
        q_cmd, grip_cmd = self._tensor(q_cmd), self._tensor(grip_cmd)
        k = q_cmd.shape[1]
        if dq_cmd is None:
            dq_cmd = torch.diff(q_cmd, dim=1, prepend=w.q_cmd[:, -1:]) * self.hz

        def one(x: Any) -> Tensor:
            x = self._tensor(x)
            return x.mean(0) if member is None else x[member]

        def held(x: Tensor) -> Tensor:
            return x[:, -1:].expand(-1, k, -1)

        new = {
            "q": one(out.q),
            "dq": one(out.dq),
            "tau": one(out.tau),
            "q_cmd": q_cmd,
            "dq_cmd": self._tensor(dq_cmd),
            "tau_cmd": held(w.tau_cmd) if tau_cmd is None else self._tensor(tau_cmd),
            "kp": held(w.kp),
            "kd": held(w.kd),
            # A gripper that closes on a part stops there; open ones are not modelled.
            "grip": held(w.grip),
            "grip_cmd": grip_cmd,
        }
        rows = {name: torch.cat([getattr(w, name), x], 1)[:, k:] for name, x in new.items()}
        return Window(**rows, axis=w.axis, in_hand=w.in_hand).map(back)

    def _doubt_read(self, logits: Tensor, place: Tensor) -> Tensor:
        off = _spread(place).mean(-1) + _spread(logits.softmax(-1)).sum(-1)
        return torch.sqrt(off) / self.scales.doubt_read

    def _tensor(self, x: Any) -> Tensor:
        like = self.scales.history_mean
        return torch.as_tensor(x, dtype=like.dtype, device=like.device)

    def _taken(self, window: Window) -> tuple[Window, Any]:
        """The window as this model's tensors, and how to give an answer back."""
        if window.q.shape[1] != self.history:
            raise ValueError(f"{window.q.shape[1]} samples of history, not {self.history}")
        kind = window.q
        w = window.map(self._tensor)
        if isinstance(kind, Tensor):
            return w, lambda x: x.to(kind.device)
        return w, lambda x: x.cpu().numpy() if isinstance(x, Tensor) else np.asarray(x)


def _squeezed(x: Tensor) -> Tensor:
    """The same up to KNEE, and growing with the logarithm beyond."""
    size = x.abs()
    return torch.where(size <= KNEE, x, x.sign() * (KNEE + torch.log1p((size - KNEE).relu())))


def _doubt_ahead(said: Said) -> Tensor:
    """(N, K) how far the members are apart, ways in units of what is on the way."""
    parts = torch.cat([said.parts[..., :6] / said.unit, said.parts[..., 6:]], -1)
    return torch.sqrt(_spread(parts).mean(-1))


def _spread(x: Tensor) -> Tensor:
    """Variance between the members; one alone never disagrees."""
    return x.var(0) if len(x) > 1 else torch.zeros_like(x[0])


def _sizes(arms: Arms, setup: Setup) -> tuple[int, int]:
    like = arms.tip
    o, T = like.new_zeros(1, 2, 14), torch.eye(4, dtype=like.dtype, device=like.device)[None]
    w = Window(o, o, o, o, o, o, o, o, o[..., :2], o[..., :2], T, T)
    seen = look(arms, w, setup)
    return seen.history.shape[-1], plan(arms, w, seen, o, o[..., :2], setup)[0].shape[-1]
