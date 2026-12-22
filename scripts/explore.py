"""Exploratory data analysis: writes figures and reports/eda_summary.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlesize": 11,
    "savefig.dpi": 160, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(config.FIGURES / f"{name}.png")
    plt.close(fig)


def barh(ax, labels, values, title, xlabel):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=BLUE, height=0.7)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set(title=title, xlabel=xlabel)
    for yi, v in zip(y, values):
        ax.text(v, yi, f" {v:,}", va="center", fontsize=8, color=MUTED)


def main():
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz")
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    x, tags, cites = load("interactions"), load("tags"), load("citations")
    names = json.loads((config.PROCESSED / "tag_names.json").read_text(encoding="utf-8"))
    per_user, per_paper = np.diff(x.indptr), np.asarray(x.sum(0)).ravel().astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, v, what, other in ((axes[0], per_user, "user", "Users"),
                               (axes[1], per_paper, "paper", "Papers")):
        ax.hist(v, bins=np.unique(np.geomspace(v.min(), v.max() + 1, 28).astype(int)),
                color=BLUE, edgecolor="white", linewidth=1)
        ax.set_xscale("log")
        ax.axvline(np.median(v), color=INK, lw=1, ls="--")
        ax.text(np.median(v) * 1.08, ax.get_ylim()[1] * 0.95, f"median {np.median(v):.0f}", fontsize=9)
        ax.set(title=f"Bookmarks per {what}", xlabel="Bookmarks (log scale)", ylabel=other)
    save(fig, "01_bookmark_distributions")

    ordered = np.sort(per_paper)[::-1]
    share = np.cumsum(ordered) / ordered.sum()
    pct = np.arange(1, len(share) + 1) / len(share)
    top20 = float(share[int(0.2 * len(share)) - 1])
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(pct * 100, share * 100, color=BLUE, lw=2)
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls="--")
    ax.text(62, 55, "if all papers were\nequally popular", fontsize=8, color=MUTED)
    ax.plot(20, top20 * 100, "o", ms=8, color=BLUE, mec="white", mew=2)
    ax.annotate(f"top 20% of papers =\n{top20:.0%} of bookmarks", (20, top20 * 100),
                xytext=(4, 72), fontsize=9,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    ax.set(title="Popularity concentration", xlabel="Papers, most bookmarked first (%)",
           ylabel="Cumulative bookmarks (%)", xlim=(0, 100), ylim=(0, 101))
    save(fig, "02_popularity_concentration")

    tag_n = np.asarray(tags.sum(0)).ravel().astype(int)
    vocab = (config.RAW / "vocabulary.dat").read_text(encoding="latin-1").split("\n")
    df = np.zeros(len(vocab), int)
    for line in open(config.RAW / "mult.dat"):
        for pair in line.split()[1:]:
            df[int(pair.split(":")[0])] += 1
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    barh(axes[0], [names[i].replace("_", " ") for i in range(20)], tag_n[:20],
         "Most frequent user tags", "Papers")
    top = np.argsort(-df)[:20]
    barh(axes[1], [vocab[i] for i in top], df[top], "Most frequent abstract keywords", "Papers")
    fig.tight_layout()
    save(fig, "03_topics_keywords")

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.hist(papers.n_words.clip(upper=600), bins=40, color=BLUE, edgecolor="white", linewidth=1)
    ax.set(title="Abstract length", xlabel="Words (last bin: 600 or more)", ylabel="Papers")
    save(fig, "04_abstract_length")

    # citeulike_id grows as papers are added to the site: an ORDER proxy, not a date.
    bins = pd.qcut(papers.citeulike_id, 10, labels=False).to_numpy()
    tagged = np.diff(tags.indptr) > 0
    probe = [t for t in ("web", "folksonomy", "sequencing", "microarray") if t in names]
    fig, axes = plt.subplots(1, len(probe), figsize=(10, 2.8), sharey=True)
    for ax, t in zip(axes, probe):
        has = tags[:, names.index(t)].toarray().ravel() > 0
        ax.plot(range(1, 11), [100 * has[(bins == b) & tagged].mean() for b in range(10)],
                color=BLUE, lw=2)
        ax.set(title=t, xlabel="ID decile (old to new)", xticks=[1, 4, 7, 10])
    axes[0].set_ylabel("% of tagged papers")
    save(fig, "05_topic_share_by_id_order")

    def ranges(v, edges):
        """Number of values in each range; the last one is open."""
        pairs = zip(edges, edges[1:] + [None])
        return [{"range": f"{a} or more" if b is None else f"{a}-{b - 1}", "count": int(((v >= a) & (v < (b or np.inf))).sum())} for a, b in pairs]

    summary = {
        "preprocessing": json.loads((config.PROCESSED / "summary.json").read_text(encoding="utf-8")),
        "researchers_by_bookmarks": ranges(per_user, [10, 15, 25, 50, 100, 200]),
        "papers_by_bookmarks": ranges(per_paper, [1, 5, 10, 20, 50, 100]),
        "top_tags": [{"name": names[i].replace("_", " "), "papers": int(tag_n[i])} for i in range(12)],
        "top_keywords": [{"name": vocab[i], "papers": int(df[i])} for i in top[:12]],
        "users": x.shape[0], "papers": x.shape[1], "bookmarks": int(x.nnz),
        "sparsity": round(1 - x.nnz / np.prod(x.shape), 5),
        "bookmarks_per_user": {k: float(f(per_user)) for k, f in
                               dict(min=np.min, median=np.median, mean=np.mean, max=np.max).items()},
        "bookmarks_per_paper": {k: float(f(per_paper)) for k, f in
                                dict(min=np.min, median=np.median, mean=np.mean, max=np.max).items()},
        "papers_with_under_5_bookmarks": int((per_paper < 5).sum()),
        "top20pct_papers_share_of_bookmarks": round(top20, 4),
        "papers_without_citation_link": int((np.diff(cites.indptr) == 0).sum()),
        "citation_edges": int(cites.nnz // 2),
        "median_abstract_words": float(papers.n_words.median()),
        "abstracts_over_350_words": int((papers.n_words > 350).sum()),
        "most_bookmarked": [{"title": papers.title[i], "bookmarks": int(per_paper[i])}
                            for i in np.argsort(-per_paper)[:10]],
    }
    (config.ROOT / "reports" / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
