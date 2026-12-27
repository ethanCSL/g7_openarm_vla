"""What ``examine`` found, for people (report.md, three figures) and programs (report.json)."""

# ruff: noqa: RUF001  the report is in Chinese

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .model import ContactModel
from .pool import FAST

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
WHO = {"model": ("M_theta", BLUE), "command": ("照命令走", ORANGE), "nothing": ("不動", MUTED)}
FIGURE_NAMES = {"model": "model", "command": "follows the command", "nothing": "stays"}
GROUPS = {
    "s mm": "軸向 s [mm]",
    "x y mm": "側向 x, y [mm]",
    "tilt deg": "傾角 [deg]",
    "turn deg": "轉角 [deg]",
}
MODE_NAMES = {"apart": "未接觸", "touching": "碰到", "mated": "已配合", "stuck": "卡住"}


def write(
    out: str | Path,
    model: ContactModel,
    sets: Mapping[str, dict[str, Any]],
    speeds: Mapping[str, Any] | None = None,
) -> Path:
    """``sets``: name of a data set -> what examine.examine, with noticed and long, returned."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    about = {"task": model.task, "holder": model.holder, "members": model.members}
    about |= {"data": model.about.data, "training": model.about.training}
    found = {"about": about, "sets": dict(sets), "speed": dict(speeds or {})}
    (out / "report.json").write_text(
        json.dumps(found, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "report.md").write_text(_text(model, sets, speeds or {}), encoding="utf-8")
    _figures(out, sets)
    return out / "report.md"


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join([*lines, *("| " + " | ".join(r) + " |" for r in rows)])


def _text(
    model: ContactModel, sets: Mapping[str, dict[str, Any]], speeds: Mapping[str, Any]
) -> str:
    names = list(sets)
    parts = [
        f"# M_theta 驗收：{model.task}",
        f"成員 {model.members} 個，看 {model.history / model.hz:.1f} s 的歷史，"
        f"預測 {model.horizon / model.hz * 1e3:.0f} ms。所有數字都來自訓練時沒看過的軌跡。",
        "## 100 ms 後的位移誤差（rms）",
        _table(
            ["資料", "量", *(v[0] for v in WHO.values())],
            [
                [n, GROUPS[g], *(f"{sets[n]['way'][g][w][-1]:.2f}" for w in WHO)]
                for n in names
                for g in GROUPS
            ],
        ),
        "模型誤差除以「照命令走」的誤差，小於 1 才有用；括號是以軌跡為單位重抽的 95% 區間。",
        _table(
            ["資料", "軸向", "側向"],
            [
                [
                    n,
                    *(
                        "{:.2f}（{:.2f} 到 {:.2f}）".format(*sets[n]["interval"][g])
                        for g in ("s mm", "x y mm")
                    ),
                ]
                for n in names
            ],
        ),
        "## 接觸模式的召回率",
        _table(
            ["資料", *MODE_NAMES.values(), "平均", "機率校準誤差"],
            [
                [
                    n,
                    *(f"{m['recall'][k]:.2f}" if k in m["recall"] else "無" for k in MODE_NAMES),
                    f"{m['balanced']:.2f}",
                    f"{m['calibration error']:.3f}",
                ]
                for n in names
                for m in [sets[n]["mode"]]
            ],
        ),
    ]
    fast = [n for n in names if "fast" in sets[n]]
    if fast:
        parts += [
            "## 快速靠近時",
            f"100 ms 內走超過 {FAST:.0f} mm 的視窗：手正把零件帶過來，還沒有接觸。"
            "其他各節的數字都不含這些視窗。",
            _table(
                ["資料", "視窗數", "量", *(v[0] for v in WHO.values()), "認得出未接觸", "懷疑度"],
                [
                    [
                        n,
                        str(r["windows"]),
                        GROUPS[g],
                        *(f"{r['way'][g][w]:.2f}" for w in WHO),
                        f"{r['apart']:.2f}",
                        f"{r['doubt']:.2f}",
                    ]
                    for n in fast
                    for r in [sets[n]["fast"]]
                    for g in ("s mm", "x y mm")
                ],
            ),
        ]
    loads = [n for n in names if "load" in sets[n]]
    if loads:
        parts += [
            "## 接觸力",
            _table(
                ["資料", "100 ms 後的力誤差 [N]", "力本身的 rms [N]"],
                [
                    [
                        n,
                        f"{sets[n]['load']['force N'][-1]:.2f}",
                        f"{sets[n]['load']['nothing'][0]:.2f}",
                    ]
                    for n in loads
                ],
            ),
            "力在 100 ms 內超過門檻、而現在還沒超過的情況，在 5% 誤報率下事先抓到的比例：",
            _table(
                ["資料", "門檻", "次數", "M_theta", "只看馬達力矩"],
                [
                    [n, limit, str(r["cases"]), f"{r['model']:.2f}", f"{r['motors']:.2f}"]
                    for n in loads
                    for limit, r in sets[n]["warning"].items()
                ],
            ),
        ]
    late = [n for n in names if sets[n].get("noticed", {}).get("cases")]
    if late:
        parts += [
            "## 卡住後多久發現（5% 誤報率）",
            _table(
                ["資料", "次數", "沒發現", "中位數 [s]", "90% [s]"],
                [
                    [
                        n,
                        str(r["cases"]),
                        str(r["missed"]),
                        f"{r.get('median s', float('nan')):.2f}",
                        f"{r.get('90 % s', float('nan')):.2f}",
                    ]
                    for n in late
                    for r in [sets[n]["noticed"]]
                ],
            ),
        ]
    parts += [
        "## 模型知不知道自己不準",
        _table(
            [
                "資料",
                "50% 範圍涵蓋",
                "90% 範圍涵蓋",
                "懷疑度平均",
                "最懷疑的 10% 誤差",
                "其他的誤差",
            ],
            [
                [
                    n,
                    f"{r['spread']['way'][0]:.2f}",
                    f"{r['spread']['way'][1]:.2f}",
                    *(
                        f"{r['doubt'][k]:.2f}" if "doubt" in r else "無"
                        for k in ("mean", "error in the most doubtful tenth", "error elsewhere")
                    ),
                ]
                for n in names
                for r in [sets[n]]
            ],
        ),
        "懷疑度（各成員分歧）在像訓練資料的地方約為 1；誤差以訓練資料的位移大小為單位。",
    ]
    if any("long" in sets[n] for n in names):
        parts += ["![從自己的預測接著往下推](long.png)"]
    parts += ["![誤差隨預測時間](horizon.png)", "![涵蓋率](spread.png)"]
    if speeds:
        parts += [
            "## 速度",
            _table(
                ["裝置", "一次幾個視窗", "read [ms]", "ahead 100 ms [ms]"],
                [
                    [device, n, f"{v['read']:.1f}", f"{v['ahead']:.1f}"]
                    for device, rows in speeds.items()
                    for n, v in rows.items()
                ],
            ),
        ]
    return "\n\n".join(parts) + "\n"


def _figures(out: Path, sets: Mapping[str, dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    groups = [g for g in GROUPS if any(sets[n]["way"][g]["nothing"][-1] > 1e-3 for n in sets)]

    def grid(name: str, value: Any, chosen: list[str], title: str) -> None:
        rows, columns = len(chosen), len(groups)
        fig, axes = plt.subplots(
            rows, columns, figsize=(2.7 * columns, 2.2 * rows + 0.5), squeeze=False, sharex=True
        )
        for i, n in enumerate(chosen):
            for j, g in enumerate(groups):
                ax = axes[i][j]
                for who, (_, color) in WHO.items():
                    x, y = value(sets[n], g, who)
                    ax.plot([0, *x], [0, *y], color=color, lw=2, label=FIGURE_NAMES[who])
                ax.set_ylim(bottom=0)
                ax.set_xlim(left=0)
                if i == 0:
                    ax.set_title(g, color=INK, fontsize=9)
                if i == rows - 1:
                    ax.set_xlabel("ms ahead")
                if j == 0:
                    ax.set_ylabel(n)
        fig.suptitle(title, x=0.01, ha="left", fontsize=10)
        fig.legend(
            *axes[0][0].get_legend_handles_labels(), loc="upper right", ncols=3, frameon=False
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / name, dpi=160)
        plt.close(fig)

    def near(r: dict[str, Any], g: str, who: str) -> tuple[list[float], list[float]]:
        y = r["way"][g][who]
        return [10.0 * (k + 1) for k in range(len(y))], y

    def far(r: dict[str, Any], g: str, who: str) -> tuple[list[float], list[float]]:
        return [1e3 * s for s in r["long"]["s"]], r["long"][who][g]

    grid("horizon.png", near, list(sets), "rms error of the parts' way")
    if chosen := [n for n in sets if "long" in sets[n]]:
        grid("long.png", far, chosen, "rms error, going on from its own predictions")
    fig, ax = plt.subplots(figsize=(4.2, 0.45 * len(sets) + 1.2))
    for i, n in enumerate(sets):
        for share, color in zip(sets[n]["spread"]["way"], (BLUE, ORANGE), strict=True):
            ax.plot(100 * share, i, "o", ms=8, color=color, mec="white", mew=1.5)
    for wanted, color in ((50, BLUE), (90, ORANGE)):
        ax.axvline(wanted, color=color, lw=1, ls="--")
        ax.text(wanted, -0.75, f"{wanted} % range", color=MUTED, ha="center", fontsize=8)
    ax.set_yticks(range(len(sets)), list(sets))
    ax.set_ylim(len(sets) - 0.5, -1.0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the truths inside; the dashed line is right")
    fig.tight_layout()
    fig.savefig(out / "spread.png", dpi=160)
    plt.close(fig)
