"""Final comparison on the TEST split.

Each model uses its best validation setting, is refitted on train + validation, and is
scored once. Its top-10 lists are cached in data/processed/test_recs with the settings used,
so adding a model does not recompute the others.

Usage: python scripts/evaluate.py [output name, default "results"] [model ...]
Writes reports/<name>.{json,md} and reports/figures/<name>_ndcg.png.
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, models
from researchhub.metrics import METRICS, ranking_metrics

K = 10
load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz")
LABELS = {"popularity": "Popularity (baseline)", "content": "Content: TF-IDF",
          "content_tags": "Content: TF-IDF + tags", "als": "Collaborative: matrix factorization",
          "item_knn": "Collaborative: item KNN", "user_knn": "Collaborative: user KNN",
          "minilm": "Content: MiniLM embeddings", "specter": "Content: SPECTER embeddings",
          "lightgcn": "Deep collaborative: LightGCN"}
CACHE = config.PROCESSED / "test_recs"


def best_params():
    best = {}
    for path in sorted((config.ROOT / "reports" / "tuning").glob("*.json")):
        if path.stem == "hybrid_weights":
            continue
        for r in json.loads(path.read_text()):
            if r["val_ndcg@10"] > best.get(r["model"], {"val_ndcg@10": -1})["val_ndcg@10"]:
                best[r["model"]] = r
    return best


def bootstrap_ci(v, rng, n=1000):
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return [round(float(q), 4) for q in np.quantile(means, [0.025, 0.975])]


def embedding_model(name):
    return lambda p: models.EmbeddingContent(np.load(config.PROCESSED / f"emb_{name}.npy"), **p)


def lightgcn(p):
    from researchhub.deep import LightGCN
    return LightGCN(**p)


def cached_recommendations(name, params, build, fit_on, users):
    CACHE.mkdir(exist_ok=True)
    recs_path, key_path = CACHE / f"{name}.npy", CACHE / f"{name}.json"
    if recs_path.exists() and key_path.exists() and json.loads(key_path.read_text()) == params:
        return np.load(recs_path)
    recs = build(params).fit(fit_on).recommend(users, K)
    np.save(recs_path, recs)
    key_path.write_text(json.dumps(params))
    return recs


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results"
    fit_on, test = load("train") + load("val"), load("test")
    assert fit_on.multiply(test).nnz == 0
    users = np.arange(test.shape[0])
    papers, tags = pd.read_parquet(config.PROCESSED / "papers.parquet"), load("tags")
    best = best_params()
    content = lambda p: models.ContentBased(models.tfidf_features(papers, tags, p["tag_weight"], p["ngrams"])[0])
    build = {"popularity": lambda p: models.Popularity(), "content": content, "content_tags": content,
             "item_knn": lambda p: models.ItemKNN(**p), "user_knn": lambda p: models.UserKNN(**p),
             "als": lambda p: models.ImplicitALS(**p), "lightgcn": lightgcn,
             "minilm": embedding_model("minilm"), "specter": embedding_model("specter")}
    wanted = sys.argv[2:] or [n for n in LABELS if n in best or n == "popularity"]

    rng = np.random.default_rng(config.SEED)
    rows, ndcg = [], {}
    for name in wanted:
        label = LABELS[name]
        params = best[name]["params"] if name in best else {}
        t = time.time()
        recs = cached_recommendations(name, params, build[name], fit_on, users)
        m = ranking_metrics(recs, test, K)
        ndcg[name] = m["ndcg"]
        rows.append({"model": name, "label": label, "params": params,
                     **{k: round(float(m[k].mean()), 4) for k in METRICS},
                     "ndcg_ci95": bootstrap_ci(m["ndcg"], rng),
                     "coverage": round(len(np.unique(recs)) / test.shape[1], 4)})
        print(label, rows[-1], f"{time.time() - t:.0f}s", flush=True)

    rows.sort(key=lambda r: -r["ndcg"])
    first = rows[0]["model"]
    gaps = {r["model"]: bootstrap_ci(ndcg[first] - ndcg[r["model"]], rng) for r in rows[1:]}
    result = {"k": K, "users": len(users), "models": rows,
              "best": first, "best_minus_other_ndcg_ci95": gaps}
    (config.ROOT / "reports" / f"{out}.json").write_text(json.dumps(result, indent=2))

    lines = ["| Model | P@10 | R@10 | NDCG@10 (95% CI) | MAP@10 | MRR@10 | Coverage |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['label']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['ndcg']:.4f} "
              f"({r['ndcg_ci95'][0]:.4f}-{r['ndcg_ci95'][1]:.4f}) | {r['map']:.4f} | {r['mrr']:.4f} | "
              f"{r['coverage']:.1%} |" for r in rows]
    (config.ROOT / "reports" / f"{out}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), "\nbest:", first, "| paired difference to others:", gaps)

    fig, ax = plt.subplots(figsize=(7.2, 0.6 + 0.43 * len(rows)))
    y, v = np.arange(len(rows))[::-1], [r["ndcg"] for r in rows]
    err = np.array([[r["ndcg"] - r["ndcg_ci95"][0], r["ndcg_ci95"][1] - r["ndcg"]] for r in rows]).T
    ax.barh(y, v, color="#257de0", height=0.62)
    ax.errorbar(v, y, xerr=err, fmt="none", ecolor="#191919", elinewidth=1, capsize=3)
    for yi, r in zip(y, rows):
        ax.text(r["ndcg_ci95"][1] + 0.003, yi, f"{r['ndcg']:.3f}", va="center", fontsize=9, color="#191919")
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.set_title("Ranking quality on the test set", loc="left", fontsize=11)
    ax.set_xlabel("NDCG@10 (bars: mean over users, lines: 95% confidence interval)", color="#666666")
    ax.tick_params(colors="#666666")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.grid(axis="x", color="#e7e7e7", lw=0.7)
    ax.set_axisbelow(True)
    fig.savefig(config.FIGURES / f"{out}_ndcg.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
