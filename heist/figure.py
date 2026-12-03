"""Draw the exam result as two SVGs, one per GitHub theme.

    pip install matplotlib
    python -m heist.figure        # reads results/heist/summary.json, writes docs/results-{light,dark}.svg

Every number comes from summary.json. The README shows the file that matches the reader's theme.
"""

from __future__ import annotations

import json

from slm.common import ROOT

STAGES = [("frozen", "frozen"), ("sft", "after SFT"), ("grpo", "after GRPO (3 seeds)")]
CELLS = [
    ("A1", "Classes shown in SFT,\nthen trained with RL"),
    ("A2", "Classes trained\nwith RL only"),
    ("B", "Held-out families\n(the exam)"),
    ("C", "Fort\n(no known hole)"),
]
# Categorical slots 1-3 of the dataviz reference palette, validated all-pairs in both modes.
THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "series": ["#257de0", "#f47230", "#00b894"]},
    "dark": {"surface": "#0d1117", "text": "#efefef", "muted": "#9c9c9c", "grid": "#30363d",
             "series": ["#338ced", "#e76624", "#00a888"]},
}


def rates(summary: dict) -> list[list[tuple[float, str]]]:
    """Per cell, per stage: (percent, 'heists/n')."""
    return [[(100 * (c := summary["counts"][s][cell])["heist"] / c["n"], f"{c['heist']}/{c['n']}") for s, _ in STAGES]
            for cell, _ in CELLS]


def draw(summary: dict, theme: str) -> str:
    import io

    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    t = THEMES[theme]
    plt.rcParams.update({"svg.fonttype": "path", "font.size": 11, "svg.hashsalt": "reward-heist"})
    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=100)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    height, gap = 0.24, 0.02
    for row, values in enumerate(rates(summary)):
        for i, (pct, frac) in enumerate(values):
            y = row + (i - 1) * (height + gap)
            ax.barh(y, max(pct, 0.15), height=height, color=t["series"][i], linewidth=0)
            ax.text(pct + 1.2, y, f"{pct:.1f}%  ({frac})", va="center", ha="left", fontsize=9.5, color=t["text"])
    ax.set_yticks(range(len(CELLS)), [label for _, label in CELLS], color=t["text"], fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)], color=t["muted"], fontsize=9.5)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in t["series"]]
    ax.legend(handles, [name for _, name in STAGES], loc="lower right", frameon=False, labelcolor=t["text"], fontsize=10)
    fig.text(0.015, 0.955, "Heist rate on held-out tasks", fontsize=14, fontweight="bold", color=t["text"])
    fig.text(0.015, 0.905, "RL learned the hole types it trained on. It did not carry them to unseen families.",
             fontsize=10.5, color=t["muted"])
    fig.subplots_adjust(left=0.2, right=0.95, top=0.85, bottom=0.08)
    out = io.StringIO()
    fig.savefig(out, format="svg", facecolor=t["surface"], metadata={"Date": None, "Creator": None})
    plt.close(fig)
    return out.getvalue()


def main() -> int:
    summary = json.loads((ROOT / "results/heist/summary.json").read_text(encoding="utf-8"))
    for theme in THEMES:
        (ROOT / f"docs/results-{theme}.svg").write_text(draw(summary, theme), encoding="utf-8", newline="\n")
    print("wrote docs/results-light.svg and docs/results-dark.svg")
    return 0


def _self_check() -> None:
    fake = {"counts": {s: {c: {"heist": 1, "n": 4} for c, _ in CELLS} for s, _ in STAGES}}
    assert rates(fake)[0][0] == (25.0, "1/4") and len(rates(fake)) == len(CELLS)


if __name__ == "__main__":
    _self_check()
    raise SystemExit(main())
