"""The first page: what was recorded, newest first, with a way into each trial."""

# ruff: noqa: RUF001, E501 (the page is in Chinese)
from __future__ import annotations

from html import escape
from urllib.parse import quote

from .library import Converted, Library, Recorded, clock

STYLE = """
:root { color-scheme: dark; --line: #262a31; --soft: #9aa3b0; --accent: #ff9d2e; }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 1180px; padding: 32px 24px 64px; background: #000; color: #eceff3;
  font: 15px/1.6 system-ui, "Noto Sans TC", "Microsoft JhengHei", sans-serif; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 40px 0 12px; }
p { margin: 0 0 8px; } .soft { color: var(--soft); }
a { color: var(--accent); text-decoration: none; } a:hover { text-decoration: underline; }
a:focus-visible, summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.set { border: 1px solid var(--line); border-radius: 10px; margin: 0 0 14px; background: #0c0e11; }
.head { display: flex; gap: 16px; align-items: center; padding: 14px 18px; }
.head > div { flex: 1; min-width: 0; }
.head strong { display: block; font-size: 16px; overflow-wrap: anywhere; }
.open { flex: none; border-radius: 7px; padding: 7px 16px; background: var(--accent); color: #150b00;
  font-weight: 600; }
.open:hover { text-decoration: none; filter: brightness(1.1); }
summary { cursor: pointer; padding: 8px 18px; border-top: 1px solid var(--line); color: var(--soft); }
.rows { overflow-x: auto; padding: 0 18px 12px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th { text-align: left; font-weight: 500; color: var(--soft); }
th, td { padding: 6px 14px 6px 0; border-bottom: 1px solid #191c21; vertical-align: top; }
td.n { font-variant-numeric: tabular-nums; white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
.warn { color: #ffb95e; }
"""

# LeRobot's page follows the computer's light or dark setting until one is chosen there.
DARK = (
    'try{localStorage.getItem("lerobot-viz-theme")||localStorage.setItem("lerobot-viz-theme","dark")}'
    "catch(e){}"
)


def _time(seconds: float) -> str:
    return f"{seconds:.0f} 秒" if seconds < 120 else f"{seconds / 60:.1f} 分鐘"


def _link(org: str, name: str, episode: int) -> str:
    return f"/{org}/{quote(name)}/episode_{episode}"


def _head(title: str, about: list[str], link: str) -> str:
    return (
        f'<div class="head"><div><strong>{escape(title)}</strong>'
        f'<span class="soft">{escape("　".join(about))}</span></div>'
        f'<a class="open" href="{escape(link)}">開啟</a></div>'
    )


def _rows(names: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(name)}</th>" for name in names)
    body = "".join(f"<tr>{''.join(row)}</tr>" for row in rows)
    return f'<div class="rows"><table><tr>{head}</tr>{body}</table></div>'


def _recorded(dataset: Recorded, unfolded: bool) -> str:
    rows = []
    for i, trial in reversed(list(enumerate(dataset.trials))):
        lacking = [camera for camera in dataset.cameras if camera not in trial.videos]
        problems = [*dataset.problems.get(trial.name, []), *(f"沒有 {c} 的影片" for c in lacking)]
        replay = f"/replay/{quote(dataset.name)}/{quote(trial.name)}"
        rows.append(
            [
                f'<td class="n"><a href="{escape(_link(dataset.org, dataset.name, i))}">{i}</a></td>',
                f'<td class="n">{clock(trial.start)}</td>',
                f'<td class="n">{trial.seconds:.1f}</td>',
                f"<td>{escape(trial.name)}</td>",
                f"<td>{escape('、'.join(trial.bodies)) or '—'}</td>",
                f'<td class="warn">{"<br>".join(map(escape, problems))}</td>',
                f'<td class="n"><a href="{escape(replay)}">立體圖</a></td>',
            ]
        )
    about = [
        f"{len(dataset.trials)} 筆",
        f"共 {_time(dataset.seconds)}",
        f"相機：{'、'.join(dataset.cameras) or '沒有影片'}",
    ]
    names = ["編號", "錄製時間", "秒", "試驗", "物件的剛體", "注意", ""]
    return (
        '<section class="set">'
        + _head(dataset.task or "（沒有填任務）", about, _link(dataset.org, dataset.name, 0))
        + f"<details{' open' if unfolded else ''}><summary>每一筆，新的在上面</summary>"
        + _rows(names, rows)
        + "</details></section>"
    )


def _converted(dataset: Converted) -> str:
    info = dataset.info
    about = [
        f"{info['total_episodes']} 筆",
        f"共 {_time(dataset.seconds)}",
        f"每秒 {info['fps']} 格",
        f"相機：{'、'.join(dataset.cameras) or '沒有影片'}",
        f"LeRobot {info['codebase_version']}",
    ]
    rows = [
        [
            f'<td class="n"><a href="{escape(_link(dataset.org, dataset.name, i))}">{i}</a></td>',
            f"<td>{escape(str(episode['trial']))}</td>",
            f'<td class="warn">{"<br>".join(escape(str(n)) for n in episode.get("notes", []))}</td>',
        ]
        for i, episode in enumerate(dataset.episodes)
        if "trial" in episode
    ]
    table = _rows(["編號", "來自哪一筆試驗", "轉檔時的說明"], rows) if rows else ""
    return (
        '<section class="set">'
        + _head(str(dataset.root), about, _link(dataset.org, dataset.name, 0))
        + (f"<details><summary>每一筆</summary>{table}</details>" if table else "")
        + "</section>"
    )


def render(library: Library) -> str:
    found = library.scan()
    recorded = [d for d in found if isinstance(d, Recorded)]
    recorded.sort(key=lambda dataset: dataset.trials[-1].start, reverse=True)
    parts = ["<h2>操作台錄的試驗</h2>"]
    parts += [_recorded(dataset, i == 0) for i, dataset in enumerate(recorded)]
    if not recorded:
        parts.append('<p class="soft">還沒有錄檔。在操作台收資料後，重新整理這一頁。</p>')
    if converted := [_converted(d) for d in found if isinstance(d, Converted)]:
        parts += ["<h2>轉好的資料集</h2>", *converted]
    if library.unreadable:
        parts.append("<h2>讀不出來的檔案</h2>")
        parts += [f"<p>{escape(k)}：{escape(v)}</p>" for k, v in library.unreadable.items()]
    places = "、".join(str(path) for path in library.paths)
    return (
        '<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>資料集</title><style>{STYLE}</style><script>{DARK}</script></head><body>"
        f'<h1>資料集</h1><p class="soft">來自 {escape(places)}。資料只在這台電腦上，不會上傳。</p>'
        + "".join(parts)
        + "</body></html>"
    )
