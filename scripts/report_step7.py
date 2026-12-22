"""Figures for the advanced strategies, from the measured JSON files."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config

read = lambda n: json.loads((config.ROOT / "reports" / f"strategy_{n}.json").read_text(encoding="utf-8"))
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def style(ax, grid):
    ax.tick_params(colors=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.grid(axis=grid, color="#e7e7e7", lw=0.7)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"{name}.png", dpi=160, bbox_inches="tight")


t, y = read("trends"), 100 * np.load(config.PROCESSED / "topic_shares.npy")
smooth = np.array([y[max(0, i - 2):i + 1].mean(0) for i in range(len(y))])
fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for ax, r in zip(axes, t["rising"][:3] + [next(f for f in t["falling"] if f["name"] == "Social Tagging")]):
    x = np.arange(1, len(y) + 1)
    ax.plot(x, y[:, r["topic"]], color="#c2c2c2", lw=1)
    ax.plot(x, smooth[:, r["topic"]], color=BLUE, lw=2)
    ax.plot(len(y) + 1, r["forecast_%"], "o", ms=8, color="white", mec=BLUE, mew=2)
    ax.text(len(y) + 2.5, r["forecast_%"], f"{r['forecast_%']:.1f}%", va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_title(r["name"], loc="left", fontsize=10)
    ax.set_xlabel("Order added (40 slices)", color=MUTED)
    ax.set_xlim(0, 48)
    ax.set_xticks([0, 10, 20, 30, 40])
    style(ax, "y")
axes[0].set_ylabel("% of papers added", color=MUTED)
axes[0].text(1, 10.4, "grey: raw   blue: 3-slice mean\ncircle: next-slice forecast", fontsize=7.5, color=MUTED, va="top")
save(fig, "step7_trends")

c = read("coldstart")["results"]
order = ["popular papers", "picks 3 topics", "saves 1 paper", "saves 3 papers", "saves 5 papers", "full history"]
fig, ax = plt.subplots(figsize=(6.6, 3))
pos, v = np.arange(len(order))[::-1], [c[n]["ndcg"] for n in order]
ax.barh(pos, v, color=BLUE, height=0.62)
for p, a in zip(pos, v):
    ax.text(a + 0.003, p, f"{a:.3f}", va="center", fontsize=9, color=INK)
ax.set_yticks(pos, [n.capitalize() for n in order])
ax.set_xlabel("NDCG@10 for 500 researchers never seen in training", color=MUTED)
ax.set_title("New users: a few saved papers go a long way", loc="left", fontsize=11)
style(ax, "x")
save(fig, "step7_coldstart")

d = read("diversity")
trades = sorted(d["test"], key=float, reverse=True)
xs, ys = [d["test"][k]["topics_in_list"] for k in trades], [d["test"][k]["ndcg"] for k in trades]
fig, ax = plt.subplots(figsize=(5.8, 3.4))
ax.plot(xs, ys, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5)
for k, label, dy in (("1.0", "no diversity", 0.007), (str(d["chosen_trade"]), "chosen", 0.007), ("0.3", "very diverse", -0.013)):
    i = trades.index(k)
    ax.text(xs[i], ys[i] + dy, label, ha="center", fontsize=9, color=INK)
ax.set_ylim(0.2, 0.31)
ax.set_xlim(2.9, 6.5)
ax.set_xlabel("Different topics in the top 10", color=MUTED)
ax.set_ylabel("NDCG@10", color=MUTED)
ax.set_title("More variety for almost no loss, up to a point", loc="left", fontsize=11)
style(ax, "both")
save(fig, "step7_diversity")
