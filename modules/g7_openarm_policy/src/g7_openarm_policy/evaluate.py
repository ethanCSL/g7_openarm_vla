"""How far a policy's predictions are from demonstrations it has not seen, in mm and degrees.

It is asked at moments of the episodes and compared with what the person did next. A small
error does not prove that the policy does the task, but one that is no better than holding
still, the line printed below it, shows that it has not learned it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from g7_openarm_optitrack import se3

from .client import PolicyClient, observation
from .layout import ACTION, SIDES, STATE, FloatArray, from_9d, slices
from .lerobot import DATA, VIDEO, pick

AHEAD_S = (0.2, 0.5, 1.0)


@dataclass
class Dataset:
    root: Path

    def __post_init__(self) -> None:
        meta = self.root / "meta"
        if not (meta / "info.json").is_file():
            raise SystemExit(f"{self.root} is no finished dataset (no meta/info.json)")
        self.info = json.loads((meta / "info.json").read_text())
        self.episodes = self._lines(meta / "episodes.jsonl")
        self.tasks = {row["task_index"]: row["task"] for row in self._lines(meta / "tasks.jsonl")}
        self.cameras = [
            key.removeprefix("observation.images.")
            for key, feature in self.info["features"].items()
            if feature["dtype"] == "video"
        ]

    @staticmethod
    def _lines(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def numbers(self, episode: int) -> tuple[np.ndarray, np.ndarray]:
        """State and action of every step."""
        chunk = episode // self.info["chunks_size"]
        path = self.root / DATA.format(episode_chunk=chunk, episode_index=episode)
        table = pq.read_table(path, columns=["observation.state", "action"])
        state, action = (np.stack(table[name].to_numpy()) for name in table.column_names)
        return state, action

    def video(self, episode: int, camera: str) -> Path:
        chunk = episode // self.info["chunks_size"]
        key = f"observation.images.{camera}"
        return self.root / VIDEO.format(episode_chunk=chunk, episode_index=episode, video_key=key)


def errors(
    predicted: dict[str, FloatArray], truth: dict[str, FloatArray], steps: list[int]
) -> dict[str, FloatArray]:
    """Per part of the action, at each of ``steps``: mm and degrees of a hand, or units."""
    out = {}
    for key, wanted in truth.items():
        got = predicted[key][steps]
        want = wanted[steps]
        if key.endswith("_eef"):
            A, B = from_9d(got), from_9d(want)
            out[f"{key} mm"] = np.linalg.norm(A[:, :3, 3] - B[:, :3, 3], axis=1) * 1e3
            out[f"{key} deg"] = se3.angle_deg(A @ se3.inv(B))
        elif key.endswith("_arm"):
            out[f"{key} deg"] = np.degrees(np.abs(got - want).max(axis=1))
        else:
            out[f"{key} openness"] = np.abs(got - want)[:, 0]
    return out


def evaluate(data: Dataset, client: PolicyClient, every_s: float, most: int) -> str:
    wants = client.modality()
    keys, horizon = wants["action"]["modality_keys"], len(wants["action"]["delta_indices"])
    fps = data.info["fps"]
    steps = [min(round(s * fps), horizon - 1) for s in AHEAD_S]
    cameras = wants["video"]["modality_keys"]
    if missing := set(cameras) - set(data.cameras):
        raise SystemExit(f"the policy needs cameras the dataset has not: {', '.join(missing)}")
    state_at, action_at = slices(STATE), slices(ACTION)
    policy: dict[str, list[FloatArray]] = defaultdict(list)
    still: dict[str, list[FloatArray]] = defaultdict(list)
    asked = 0
    for index, episode in enumerate(data.episodes):
        state, action = data.numbers(index)
        at = np.arange(0, len(state) - horizon + 1, max(round(every_s * fps), 1))
        at = at[: max(most - asked, 0)]
        if not len(at):
            continue
        frames = {name: list(pick(data.video(index, name), at)) for name in cameras}
        for i, step in enumerate(at):
            images = {k: cv2.cvtColor(v[i], cv2.COLOR_BGR2RGB)[None] for k, v in frames.items()}
            now = {k: state[step, state_at[k]] for k in wants["state"]["modality_keys"]}
            got = client.action(observation(images, now, episode["tasks"][0]))
            truth = {k: action[step : step + horizon, action_at[k]] for k in keys}
            # What a policy that asks for nothing new would say.
            hold = {k: np.repeat(truth[k][:1], horizon, axis=0) for k in keys}
            for total, guess in ((policy, got), (still, hold)):
                for name, values in errors(guess, truth, steps).items():
                    total[name].append(values)
        asked += len(at)
    if not asked:
        raise SystemExit(f"no episode is longer than the {horizon} steps the policy predicts")
    ahead = [s / fps for s in steps]
    lines = [f"{asked} moments of {len(data.episodes)} episodes, mean error after"]
    lines += [f"{'':26}" + "".join(f"{s:9.2f} s" for s in ahead)]
    for name in policy:
        for label, total in ((name, policy), ("  holding still", still)):
            mean = np.mean(total[name], axis=0)
            lines.append(f"{label:26}" + "".join(f"{v:11.3g}" for v in mean))
    return "\n".join(lines)


def describe(data: Dataset) -> str:
    """What a dataset holds, and what looks odd in it."""
    fps, episodes = data.info["fps"], data.episodes
    lengths = np.array([e["length"] for e in episodes]) / fps
    lines = [
        f"{len(episodes)} episodes, {lengths.sum() / 60:.1f} min "
        f"({lengths.min():.1f} to {lengths.max():.1f} s each), {fps} steps per second",
        "cameras: "
        + ", ".join(
            f"{name} {data.info['features'][f'observation.images.{name}']['shape'][1]}x"
            f"{data.info['features'][f'observation.images.{name}']['shape'][0]}"
            for name in data.cameras
        ),
        "tasks (copy the words into policy.toml):",
    ]
    for task in data.tasks.values():
        count = sum(task in e["tasks"] for e in episodes)
        lines.append(f"  {count:4} x {task}")
    parts = slices(ACTION)
    fast, apart = [], []
    for index in range(len(episodes)):
        state, action = data.numbers(index)
        for side in SIDES:
            hand = action[:, parts[f"{side}_eef"]][:, :3]
            fast.append(np.linalg.norm(np.diff(hand, axis=0), axis=1) * fps)
            measured = state[:, slices(STATE)[f"{side}_eef"]][:, :3]
            apart.append(np.linalg.norm(hand - measured, axis=1) * 1e3)
    speed, lag = np.concatenate(fast), np.concatenate(apart)
    lines.append(
        f"asked hand speed: {np.percentile(speed, 95):.2f} m/s (95 %), {speed.max():.2f} at most"
    )
    lines.append(
        f"measured hand to asked hand: {np.median(lag):.0f} mm (median), "
        f"{np.percentile(lag, 95):.0f} mm (95 %)"
    )
    lines += [f"note {e['trial']}: {note}" for e in episodes for note in e.get("notes", [])]
    return "\n".join(lines)
