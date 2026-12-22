"""Build the Step 4 figures and the result tables from the measured JSON files."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config

R = config.ROOT / "reports"
read = lambda n: json.loads((R / f"{n}.json").read_text())
q, speed, scale, hyb = read("system_quality"), read("system_speed"), read("system_scale"), read("results_hybrid")
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
NAMES = {"hybrid_adaptive": "Hybrid: adaptive", "hybrid_full": "Hybrid: full",
         "hybrid_full_tags": "Hybrid: full + tags*", "hybrid_rank_fusion": "Hybrid: rank fusion",
         "hybrid_collaborative_only": "Collaborative models only (ablation)",
         "hybrid_two_way": "Hybrid: matrix factorization + TF-IDF", "als": "Matrix factorization",
         "lightgcn": "LightGCN", "user_knn": "User KNN", "item_knn": "Item KNN", "content_tags": "TF-IDF + tags*",
         "minilm": "MiniLM", "content": "TF-IDF", "specter": "SPECTER", "popularity": "Popularity"}
order = sorted(q, key=lambda n: -q[n]["ndcg"])


def style(ax, grid):
    ax.tick_params(colors=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.grid(axis=grid, color="#e7e7e7", lw=0.7)
    ax.set_axisbelow(True)


groups = list(q["als"]["ndcg_by_known_bookmarks"])
fig, ax = plt.subplots(figsize=(7, 3.6))
for n, color, dx in (("als", ORANGE, -0.2), ("hybrid_adaptive", BLUE, 0.2)):
    v = [q[n]["ndcg_by_known_bookmarks"][g] for g in groups]
    ax.bar(np.arange(len(groups)) + dx, v, 0.37, color=color, label=NAMES[n])
    for i, y in enumerate(v):
        ax.text(i + dx, y + 0.006, f"{y:.3f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(len(groups)), groups)
ax.set_xlabel("Bookmarks known for the researcher", color=MUTED)
ax.set_ylabel("NDCG@10", color=MUTED)
ax.set_title("The hybrid helps every group of researchers", loc="left", fontsize=11)
ax.legend(frameon=False, loc="upper left")
style(ax, "y")
fig.savefig(config.FIGURES / "step4_by_activity.png", dpi=160, bbox_inches="tight")

panels = [("ndcg", "Accuracy (NDCG@10)"), ("coverage", "Coverage"), ("diversity", "Diversity"), ("novelty_bits", "Novelty (bits)")]
fig, axes = plt.subplots(1, 4, figsize=(12, 4.6), sharey=True)
y = np.arange(len(order))[::-1]
for ax, (key, title) in zip(axes, panels):
    v = [q[n][key] for n in order]
    ax.barh(y, v, color=BLUE, height=0.65)
    for yi, x in zip(y, v):
        ax.text(x, yi, f" {x:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_xlim(0, max(v) * 1.2)
    ax.set_title(title, loc="left", fontsize=10)
    style(ax, "x")
axes[0].set_yticks(y, [NAMES[n] for n in order])
fig.tight_layout()
fig.savefig(config.FIGURES / "step4_quality.png", dpi=160, bbox_inches="tight")

t = ["| Model | NDCG@10 | Coverage | Diversity | Novelty (bits) | Exposure Gini |", "|---|---|---|---|---|---|"]
t += [f"| {NAMES[n]} | {q[n]['ndcg']:.4f} | {q[n]['coverage']:.1%} | {q[n]['diversity']:.3f} | {q[n]['novelty_bits']:.2f} | {q[n]['exposure_gini']:.3f} |" for n in order]
h = ["| Version | P@10 | R@10 | NDCG@10 | MAP@10 | MRR@10 | NDCG gain over MF (95% CI) |", "|---|---|---|---|---|---|---|"]
h += [f"| {NAMES['hybrid_' + n]} | {v['precision']:.4f} | {v['recall']:.4f} | {v['ndcg']:.4f} | {v['map']:.4f} | {v['mrr']:.4f} | {v['gain_over_als_ci95'][0]:+.4f} to {v['gain_over_als_ci95'][1]:+.4f} |"
      for n, v in sorted(hyb.items(), key=lambda kv: -kv[1]["ndcg"])]
label = {**NAMES, "tfidf": "TF-IDF", "tags": "Tags only"}
s = ["| Model | Fit (s) | Memory (MB) | One request, median (ms) | p95 (ms) | Researchers/s in batch |", "|---|---|---|---|---|---|"]
s += [f"| {label[n]} | {v['fit_seconds']} | {v['memory_mb']} | {v['median_ms']} | {v['p95_ms']} | {v['users_per_second_batched']:,.0f} |" for n, v in speed.items()]
c = ["| Model | Share of data | Researchers | Papers | Bookmarks | Fit (s) | Memory (MB) | One request (ms) |", "|---|---|---|---|---|---|---|---|"]
c += [f"| {label[r['model']]} | {r['share']:.0%} | {r['users']:,} | {r['papers']:,} | {r['bookmarks']:,} | {r['fit_seconds']} | {r['memory_mb']} | {r['median_ms']} |" for r in sorted(scale, key=lambda r: r["model"])]
(R / "results_step4.md").write_text("\n\n".join(f"### {a}\n\n" + "\n".join(b) for a, b in (
    ("Hybrid versions, test set", h), ("Beyond accuracy, test set", t), ("Speed and memory", s), ("Scalability", c))) + "\n", encoding="utf-8")
print((R / "results_step4.md").read_text(encoding="utf-8"))
