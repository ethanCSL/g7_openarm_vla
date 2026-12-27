"""verdict.md, verdict.json and the figures of `judge`."""

# ruff: noqa: RUF001  the report is in Chinese

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from .report import BLUE, GRID, GROUP_UNITS, INK, MUTED, ORANGE, _axes
from .residual import CHANNELS, FORCES, Residual
from .task import Task
from .verdict import Verdict

STEADY = "identified + steady brake"
NAMES = {
    "initial": "初始模擬",
    "identified": "只做參數辨識",
    STEADY: "參數辨識＋固定大小的煞車",
    "identified + residual": "參數辨識＋神經殘差",
    "refit": "參數用更多短窗再找一次",
    "truth": "代入真參數",
    "truth + residual": "真參數＋神經殘差",
    "truth + what is missing": "真參數＋隱藏的效應（下限）",
}


def as_dict(v: Verdict) -> dict:
    return {
        "windows": v.windows,
        "trials": v.trials,
        "costs": v.costs,
        "errors": {
            m.variant.name: {
                g: {"median": float(np.median(e)), "p95": float(np.percentile(e, 95))}
                for g, e in m.errors.items()
            }
            for m in v.measured
        },
        "gain": dict(zip(("cost", "low", "high"), v.gain, strict=True)),
        "free_space": v.free,
        "share_of_parameters": v.share,
        "learned": v.learned,
    }


def markdown(v: Verdict, task: Task, residual: Residual, simulator: str) -> str:
    what = residual.settings
    out = [
        f"# 神經殘差驗收：{task.name}",
        "",
        f"模擬器 {simulator}。{len(v.trials)} 段沒看過的軌跡、{v.windows} 個短窗，"
        "參數辨識、訓練與挑選都沒有用到。",
        "",
        "## 重播誤差",
        "",
        "正規化誤差，1 代表只剩量測雜訊。",
        "",
        "| 模擬 | 全部 | 接合前 | 接合後 |",
        "|---|---|---|---|",
    ]
    for m in v.measured:
        c = v.costs[m.variant.name]
        cells = " | ".join(f"{c[k]:.3f}" if k in c else "—" for k in ("all", "apart", "mated"))
        out.append(f"| {NAMES.get(m.variant.name, m.variant.name)} | {cells} |")
    gain, low, high = v.gain
    before, after = v.costs["identified"], v.costs["identified + residual"]
    better = sum(after[t] < before[t] for t in v.trials)
    out += [
        "",
        f"加上殘差後少了 {gain:.3f}，95% 區間 {low:.3f} 到 {high:.3f}（以整段軌跡重抽）；"
        f"{len(v.trials)} 段中有 {better} 段變好。",
        "",
        *(
            [
                f"煞車不用網路、每個時刻都一樣大時是 {v.costs[STEADY]['all']:.3f}，"
                "和神經殘差的差距才是網路的貢獻。",
                "",
            ]
            if STEADY in v.costs
            else []
        ),
        "各組方均根誤差，中位數 / 95 百分位：",
        "",
    ]
    groups = list(v.measured[0].errors)
    out.append(
        "| 模擬 | " + " | ".join(f"{g} [{GROUP_UNITS.get(g, 'deg')}]" for g in groups) + " |"
    )
    out.append("|---" * (len(groups) + 1) + "|")
    for m in v.measured:
        row = [f"{np.median(e):.2f} / {np.percentile(e, 95):.2f}" for e in m.errors.values()]
        out.append(f"| {NAMES.get(m.variant.name, m.variant.name)} | " + " | ".join(row) + " |")
    out += ["", "![誤差](verdict.png)", "", "## 自由空間", ""]
    if v.free:
        f = v.free
        out += [
            f"- 距離閘關著的時刻占 {100 * f['ticks_apart']:.0f}%，"
            f"殘差最大是上限的 {f['largest_apart']:.3g} 倍。",
            f"- 整窗都沒有接近的短窗有 {f['windows_apart']:.0f} 個，"
            f"加不加殘差的軌跡差 {f['difference_apart']:.3g}。",
            f"- 可能接觸時，殘差的方均根是上限的 {100 * f['rms_touching']:.0f}%，"
            f"有 {100 * f['at_limit']:.0f}% 的時刻頂到上限的 95%。",
        ]
    out += ["", "## 是不是只在補參數的偏差", ""]
    if v.share is not None:
        out.append(
            f"- 殘差造成的改變，有 {100 * v.share:.0f}% 可以用調整參數做到（線性估計）；"
            "其餘是參數做不到的。"
        )
    if "refit" in v.costs:
        out.append(
            f"- 用更多短窗把參數再找一次，誤差是 {v.costs['refit']['all']:.3f}；"
            f"加殘差是 {after['all']:.3f}。"
        )
    if "truth" in v.costs:
        a, b = v.costs["truth"]["all"], v.costs["truth + residual"]["all"]
        out.append(f"- 把同一個殘差放到真參數上：{a:.3f} 變成 {b:.3f}。只在補偏差的話會變差。")
    if v.learned:
        x = v.learned
        out += [
            "",
            "## 學到的力與隱藏的力",
            "",
            f"接合後、正在移動的 {x['ticks']:.0f} 個時刻：相關係數 {x['correlation']:.2f}，"
            f"大小是真值的 {x['slope']:.2f} 倍；"
            f"真值方均根 {x['rms_true']:.3f}，扣掉學到的還剩 {x['rms_left']:.3f} "
            f"{'N·m' if task.coupling.kind == 'helix' else 'N'}。"
            f"其他方向（真值是 0）的方均根是上限的 {100 * x['others']:.0f}%。",
            "",
            "![力](force.png)",
        ]
    limits = [
        f"{'煞車' if name.startswith('brake') else '推力'} `{name.removeprefix('brake ')}` {x:g} "
        f"{'N' if CHANNELS.index(name.removeprefix('brake ')) < FORCES else 'N·m'}"
        for name, x in zip(what.names, what.bounds, strict=True)
    ]
    out += ["", f"殘差上限：{'、'.join(limits)}。"]
    return "\n".join(out) + "\n"


def figure_costs(v: Verdict, path: Path) -> None:
    """The cost of every variant: all windows, and every recording on its own."""
    names = [m.variant.name for m in v.measured]
    fig, (ax,) = _axes(7.5, 0.42 * len(names) + 1.0, [1.0])
    y = np.arange(len(names))[::-1]
    for k, name in zip(y, names, strict=True):
        c = v.costs[name]
        color = ORANGE if name == "identified + residual" else BLUE
        ax.barh(k, c["all"], height=0.5, color=color, zorder=2)
        ax.plot([c[t] for t in v.trials], [k] * len(v.trials), "o", ms=4, mfc="white", mec=INK,
                mew=0.8, zorder=3)  # fmt: skip
        most = max(c["all"], *(c[t] for t in v.trials))
        ax.text(most * 1.03, k, f"{c['all']:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, names, color=INK)
    ax.set_xlabel(
        "normalised error on unseen recordings (circles: one recording each)",
        fontsize=8,
        color=MUTED,
    )
    ax.margins(x=0.12)
    ax.set_xlim(left=0.0)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(path)


def figure_force(v: Verdict, task: Task, path: Path) -> None:
    """The learned force along the part's motion against the hidden one, over the place."""
    assert v.curve is not None
    place, way, true, got = v.curve
    helix = task.coupling.kind == "helix"
    fig, axes = _axes(8.0, 3.0, [1.0, 1.0])
    unit = "N m" if helix else "N"
    bins = np.linspace(place.min(), place.max(), 19)
    for ax, sign in zip(axes, (1.0, -1.0), strict=True):
        on = way == sign
        ax.plot(place[on], got[on], ".", ms=2, color=BLUE, alpha=0.25, zorder=1)
        middle, a, b = [], [], []
        for lo, hi in pairwise(bins):
            some = on & (place >= lo) & (place < hi)
            if np.count_nonzero(some) >= 5:
                middle.append((lo + hi) / 2)
                a.append(np.median(true[some]))
                b.append(np.median(got[some]))
        ax.plot(middle, a, color=ORANGE, lw=2, label="hidden", zorder=3)
        ax.plot(middle, b, color=BLUE, lw=2, label="learned", zorder=3)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        if helix:
            title = "turning on" if sign * task.coupling.lead > 0 else "turning off"
        else:
            title = "going in" if sign > 0 else "coming out"
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("turn [deg]" if helix else "depth [mm]", fontsize=8, color=MUTED)
    axes[0].set_ylabel(f"on the moving part [{unit}]", fontsize=8, color=MUTED)
    axes[0].legend(frameon=False, fontsize=8)
    low = min(ax.get_ylim()[0] for ax in axes)
    high = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low, high)
    fig.savefig(path)


def save(v: Verdict, task: Task, residual: Residual, folder: str | Path, simulator: str) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(as_dict(v), indent=2, ensure_ascii=False)
    (folder / "verdict.json").write_text(text + "\n", encoding="utf-8")
    figure_costs(v, folder / "verdict.png")
    if v.curve is not None:
        figure_force(v, task, folder / "force.png")
    (folder / "verdict.md").write_text(markdown(v, task, residual, simulator), encoding="utf-8")
    return folder / "verdict.md"
