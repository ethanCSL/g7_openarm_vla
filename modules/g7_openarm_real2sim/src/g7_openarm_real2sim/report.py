"""What an identification found, for people (report.md, two figures) and programs (result.json)."""

# ruff: noqa: RUF001  the report is in Chinese

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .identify import Search
from .params import ParameterSpace
from .sensitivity import Sensitivity

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
UNITS = {
    "friction": "",
    "joint_friction": "×",
    "stiffness": "N/m",
    "clearance": "mm",
    "grip_force": "N",
    "delay": "s",
}
GROUP_UNITS = {"position": "mm", "slide": "mm"}  # the others are in degrees


@dataclass
class Result:
    space: ParameterSpace
    task: str
    simulator: str
    searches: list[Search]
    costs: list[float]  # of every search's answer on the windows of all of them
    best: np.ndarray  # (K,) in the unit cube
    sensitivity: Sensitivity
    fitted: list[str]  # names of the trials
    held_out: list[str]
    windows: tuple[int, int]  # fitted, held out
    errors: dict[str, dict[str, np.ndarray]]  # "before" / "after" -> group -> (W,) held out
    cost: dict[str, float]  # "before" / "after" on the held-out windows
    truth: dict[str, float] | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def values(self) -> dict[str, float]:
        return {k: float(v[0]) for k, v in self.space.values(self.best).items()}

    @property
    def spread(self) -> np.ndarray:
        """(K,) standard deviation of the searches' answers, on the search scale."""
        if len(self.searches) < 2:
            return np.zeros(len(self.space))
        spans = np.array([p.span for p in self.space.free])
        return np.asarray(np.std([s.best for s in self.searches], axis=0, ddof=1) * spans)

    @property
    def std(self) -> np.ndarray:
        """(K,) from the noise and from the searches' disagreement together."""
        return np.hypot(self.sensitivity.std, self.spread)

    def unknown(self) -> np.ndarray:
        """(K,) parameters that these recordings do not pin down."""
        return np.asarray(~self.sensitivity.seen | (self.std > self.sensitivity.limit))

    def covariance(self) -> np.ndarray:
        """(K, K) on the search scale: how the parameters may be drawn for training."""
        s = self.sensitivity
        wider = self.std / np.sqrt(np.diag(s.covariance))
        return np.asarray(s.covariance * np.outer(wider, wider))

    def together(self, i: int, j: int) -> tuple[float, float]:
        """``Sensitivity.constrained``, with the searches' disagreement about the combination."""
        a, std = self.sensitivity.constrained(i, j)
        if len(self.searches) > 1:
            spans = [p.span for p in self.space.free]
            found = [s.best[i] * spans[i] + a * s.best[j] * spans[j] for s in self.searches]
            std = float(np.hypot(std, np.std(found, ddof=1)))
        return a, std

    def interval(self, k: int, by: float = 2.0) -> tuple[float, float]:
        p = self.space.free[k]
        x = float(p.to_scale(p.low)) + self.best[k] * p.span
        low, high = (
            np.clip(x + s * by * self.std[k], *map(p.to_scale, (p.low, p.high))) for s in (-1, 1)
        )
        return float(p.from_scale(low)), float(p.from_scale(high))

    # ------------------------------------------------------------------ files

    def as_dict(self) -> dict[str, Any]:
        s, unknown = self.sensitivity, self.unknown()
        parameters = {}
        for k, p in enumerate(self.space.free):
            low, high = self.interval(k)
            parameters[p.name] = {
                "value": self.values[p.name],
                "low": low,
                "high": high,
                "std": float(self.std[k]),
                "scale": p.scale,
                "kind": p.kind,
                "determined": not bool(unknown[k]),
                **({"truth": self.truth[p.name]} if self.truth else {}),
            }
        return {
            "task": self.task,
            "simulator": self.simulator,
            "parameters": parameters,
            "fixed": {p.name: p.initial for p in self.space.all if p.fixed},
            "order": self.space.names,
            "mean_on_scale": [float(p.to_scale(self.values[p.name])) for p in self.space.free],
            "covariance_on_scale": self.covariance().tolist(),
            "correlation": s.correlation.tolist(),
            "tied": s.tied(),
            "information_by_group": {k: v.tolist() for k, v in s.by_group.items()},
            "fitted": self.fitted,
            "held_out": self.held_out,
            "windows": list(self.windows),
            "held_out_error": {
                when: {g: _quantiles(v) for g, v in groups.items()}
                for when, groups in self.errors.items()
            },
            "held_out_cost": self.cost,
            "search_costs": self.costs,
        }

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.as_dict(), indent=2, ensure_ascii=False)
        (folder / "result.json").write_text(text + "\n", encoding="utf-8")
        figure_parameters(self, folder / "parameters.png")
        figure_errors(self, folder / "errors.png")
        (folder / "report.md").write_text(markdown(self), encoding="utf-8")
        return folder / "report.md"


def _quantiles(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.quantile(x, [0.25, 0.5, 0.75, 0.95])] if len(x) else []


def load_values(path: str | Path) -> dict[str, float]:
    """Parameters from a result.json, or from a plain {name: value} JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "parameters" in data:
        return {k: float(v["value"]) for k, v in data["parameters"].items()} | data["fixed"]
    return {k: float(v) for k, v in data.items()}


# ---------------------------------------------------------------- words


def _number(x: float) -> str:
    return f"{x:.0f}" if abs(x) >= 1000 else f"{x:.3g}"


def _tex(name: str) -> str:
    return r"\text{" + name.replace("_", r"\_") + "}"


def markdown(r: Result) -> str:
    s, unknown, names = r.sensitivity, r.unknown(), r.space.names
    out = [
        f"# 參數辨識結果：{r.task}",
        "",
        f"模擬器 {r.simulator}。用 {len(r.fitted)} 段軌跡、{r.windows[0]} 個短窗辨識，"
        f"再用沒看過的 {len(r.held_out)} 段、{r.windows[1]} 個短窗驗收。",
        "",
        "## 參數",
        "",
        "區間為 $\\pm 2\\sigma$，$\\sigma$ 合併了量測雜訊與各次搜尋之間的差異。",
        "",
        "| 參數 | 找到的值 | $\\pm 2\\sigma$ 區間 |" + (" 真值 |" if r.truth else "") + " 判定 |",
        "|---|---|---|" + ("---|" if r.truth else "") + "---|",
    ]
    for k, p in enumerate(r.space.free):
        low, high = r.interval(k)
        unit = UNITS[p.kind]
        cells = [
            f"`{p.name}`",
            f"{_number(r.values[p.name])} {unit}".strip(),
            f"{_number(low)} 到 {_number(high)}",
        ]
        if r.truth:
            cells.append(_number(r.truth[p.name]))
        cells.append("資料定不出來" if unknown[k] else "可用")
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "![參數](parameters.png)", "", "## 分不開的參數", ""]
    tied = s.tied()
    for a, b, rho in tied:
        i, j = names.index(a), names.index(b)
        power, std = r.together(i, j)
        logs = s.scales[i] == s.scales[j] == "log"
        if logs:
            known = f"${_tex(a)} \\cdot {_tex(b)}^{{{power:.2f}}}$"
            well = f"標準差約 {max(100 * std, 1):.0f}%"
        else:
            known, well = f"{a} 與 {b} 的一個組合", f"$\\sigma = {std:.3g}$（搜尋尺度）"
        out.append(
            f"- `{a}` 與 `{b}`：相關係數 $\\rho = {rho:.2f}$。單獨的值不可信，"
            f"能定出來的是 {known}，{well}。"
        )
    if not tied:
        out.append("沒有任何一對參數的相關係數超過 0.9。")
    if np.any(unknown):
        lost = "、".join(f"`{n}`" for n, u in zip(names, unknown, strict=True) if u)
        out += ["", f"這批資料定不出來的參數：{lost}。要加會激發它們的動作，或另外量測後固定。"]
    out += [
        "",
        "## 沒看過的軌跡上的誤差",
        "",
        "每個短窗從真實狀態重設，再送同一串指令；表內是方均根誤差在各短窗的中位數與 95 百分位。",
        "",
        "| 項目 | 辨識前 | 辨識後 | 單位 |",
        "|---|---|---|---|",
    ]
    for group, before in r.errors["before"].items():
        after = r.errors["after"][group]
        cells = [f"{np.median(x):.2f} / {np.quantile(x, 0.95):.2f}" for x in (before, after)]
        out.append(f"| {group} | {cells[0]} | {cells[1]} | {GROUP_UNITS.get(group, 'deg')} |")
    out += [
        "",
        f"正規化的總誤差從 {r.cost['before']:.2f} 變成 {r.cost['after']:.2f}；1 代表只剩量測雜訊。",
        "",
        "![誤差](errors.png)",
        "",
    ]
    if r.notes:
        out += ["## 備註", "", *(f"- {n}" for n in r.notes), ""]
    return "\n".join(out)


# ---------------------------------------------------------------- figures


def _axes(width: float, height: float, columns: Sequence[float]) -> tuple[Any, list[Any]]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), dpi=200, facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(columns), gridspec_kw={"width_ratios": list(columns)})
    axes = list(np.atleast_1d(axes))
    for ax in axes:
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    return fig, axes


def figure_parameters(r: Result, path: Path) -> None:
    """Where each parameter is in its search range, and which ones move together."""
    K, names = len(r.space), r.space.names
    fig, (ax, grid) = _axes(10.0, 0.42 * K + 1.5, (1.5, 1.0))
    y = np.arange(K)[::-1]
    unknown = r.unknown()
    ax.barh(y, 1.0, height=0.5, color="#f4f4f4", zorder=0)
    for k, p in enumerate(r.space.free):
        low, high = (float(r.space.to_unit(r.values | {p.name: v})[k]) for v in r.interval(k))
        ax.plot([low, high], [y[k]] * 2, color=BLUE, lw=2, solid_capstyle="round", zorder=2)
        face = "white" if unknown[k] else BLUE
        ax.plot(r.best[k], y[k], "o", ms=8, mfc=face, mec=BLUE, mew=2, zorder=3)
        if r.truth:
            at = float(r.space.to_unit(r.truth)[k])
            ax.plot([at] * 2, [y[k] - 0.34, y[k] + 0.34], color=ORANGE, lw=2.5, zorder=4)
        for x, v, align in ((0.0, p.low, "left"), (1.0, p.high, "right")):
            ax.text(x, y[k] - 0.42, _number(v), ha=align, va="center", fontsize=6.5, color=MUTED)
        ax.text(
            1.03,
            y[k],
            f"{_number(r.values[p.name])} {UNITS[p.kind]}",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.set(xlim=(-0.02, 1.25), ylim=(-0.7, K - 0.3), yticks=y, xticks=[])
    ax.set_yticklabels(names, color=INK)
    ax.plot([], [], "o-", color=BLUE, lw=2, ms=6, label="found, ±2σ")
    ax.plot([], [], "o", mfc="white", mec=BLUE, mew=2, ms=6, label="found, not determined")
    if r.truth:
        ax.plot([], [], color=ORANGE, lw=2.5, label="hidden true value")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, frameon=False, fontsize=8)
    from matplotlib.colors import LinearSegmentedColormap

    colors = LinearSegmentedColormap.from_list("d", [ORANGE, "#f0f0f0", BLUE])
    c = r.sensitivity.correlation
    grid.imshow(c, cmap=colors, vmin=-1, vmax=1)
    for i in range(K):
        for j in range(K):
            if i != j and abs(c[i, j]) >= 0.3:
                ink = "white" if abs(c[i, j]) > 0.75 else INK
                grid.text(j, i, f"{c[i, j]:.1f}", ha="center", va="center", fontsize=7, color=ink)
    grid.set_xticks(range(K), names, rotation=40, ha="right")
    grid.set_yticks(range(K), names)
    grid.set_title("correlation of the estimates", fontsize=9, color=INK, loc="left")
    fig.savefig(path)


def figure_errors(r: Result, path: Path) -> None:
    """Share of the held-out windows below an error, one panel per group."""
    groups = list(r.errors["before"])
    fig, axes = _axes(2.4 * len(groups), 2.7, [1.0] * len(groups))
    for ax, group in zip(axes, groups, strict=True):
        for when, color in (("before", ORANGE), ("after", BLUE)):
            found = np.sort(r.errors[when][group])
            ax.step(
                np.r_[found[0], found],
                np.linspace(0, 100, len(found) + 1),
                where="post",
                color=color,
                lw=2,
                label=f"{when} identification",
            )
        both = np.concatenate([r.errors[w][group] for w in ("before", "after")])
        low, high = max(both.min() * 0.8, 1e-3), both.max() * 1.2
        ticks = [b * 10.0**e for e in range(-3, 3) for b in (1, 2, 5)]
        ticks = [x for x in ticks if low <= x <= high]
        if len(ticks) > 6:  # every other one, or the numbers run into each other
            ticks = ticks[::2]
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
        ax.set_xticks([], minor=True)
        ax.set_xlim(low, high)
        ax.set_ylim(0, 101)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel(f"rms error [{GROUP_UNITS.get(group, 'deg')}]", fontsize=8, color=MUTED)
        ax.set_title(group, fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel("held-out windows [%]", fontsize=8, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=2, frameon=False, fontsize=8)
    fig.savefig(path)


def table(values: Mapping[str, float]) -> str:
    return "  ".join(f"{k} {_number(v)}" for k, v in values.items())
