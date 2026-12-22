"""Tune one model family on the VALIDATION split (selection metric: NDCG@10).

Usage: python scripts/tune.py {content,knn,als,minilm,specter,lightgcn}
"""
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, models
from researchhub.metrics import ranking_metrics

OUT = config.ROOT / "reports" / "tuning"
load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz")

LIGHTGCN_GRID = [dict(dim=64, layers=2, temperature=t) for t in (0.1, 0.15, 0.2, 0.07)] + [
    dict(dim=128, layers=2, temperature=0.1), dict(dim=256, layers=2, temperature=0.1)]


def main(family):
    train, val = load("train"), load("val")
    users = np.arange(train.shape[0])
    path = OUT / f"{family}.json"
    results = json.loads(path.read_text()) if path.exists() else []  # resume finished trials

    def trial(name, params, model):
        for r in results:
            if r["model"] == name and r["params"] == params:
                return r["val_ndcg@10"]
        t = time.time()
        ndcg = ranking_metrics(model.fit(train).recommend(users), val)["ndcg"].mean()
        results.append({"model": name, "params": params, "val_ndcg@10": round(float(ndcg), 5),
                        "seconds": round(time.time() - t, 1)})
        print(results[-1], flush=True)
        path.write_text(json.dumps(results, indent=2))
        return ndcg

    if family == "content":
        papers, tags = pd.read_parquet(config.PROCESSED / "papers.parquet"), load("tags")
        for ngrams, tag_weight in [(1, 0.0), (2, 0.0), (1, 0.5), (1, 1.0), (1, 1.5), (2, 1.0), (2, 1.5)]:
            if any(r["params"] == dict(ngrams=ngrams, tag_weight=tag_weight) for r in results):
                continue
            f, _ = models.tfidf_features(papers, tags, tag_weight, ngrams)
            trial("content_tags" if tag_weight else "content",
                  dict(ngrams=ngrams, tag_weight=tag_weight), models.ContentBased(f))
    elif family == "knn":
        for name, cls, ks in [("item_knn", models.ItemKNN, [50, 100, 200, 400, 800]),
                              ("user_knn", models.UserKNN, [10, 20, 30, 50, 100, 200, 400])]:
            for k, shrink, idf in product(ks, [0, 10], [False, True]):
                p = dict(k=k, shrink=shrink, idf=idf)
                trial(name, p, cls(**p))
    elif family == "als":
        # coarse search with a small model, then a larger one around the best setting
        best = max(({"unobserved": a, "reg": r} for a, r in product([0.001, 0.003, 0.01, 0.03, 0.1, 0.3], [0.003, 0.01, 0.03])),
                   key=lambda p: trial("als", dict(factors=64, iterations=5, **p),
                                       models.ImplicitALS(factors=64, iterations=5, **p)))
        for factors in (64, 128, 200, 300):
            p = dict(factors=factors, iterations=10, **best)
            trial("als", p, models.ImplicitALS(**p))
        # the best regularisation of a small model does not transfer to a larger one: search again
        for factors, unobserved, reg in [
                (200, 0.01, 0.003), (200, 0.01, 0.01), (200, 0.01, 0.03), (200, 0.003, 0.01),
                (200, 0.003, 0.03), (200, 0.003, 0.003), (200, 0.01, 0.001), (200, 0.03, 0.003),
                (400, 0.01, 0.003), (400, 0.003, 0.01), (400, 0.03, 0.003)]:
            p = dict(factors=factors, iterations=10, unobserved=unobserved, reg=reg)
            trial("als", p, models.ImplicitALS(**p))
    elif family in ("minilm", "specter"):
        emb = np.load(config.PROCESSED / f"emb_{family}.npy")
        for center, interests in product([False, True], [1, 3, 5, 10]):
            p = dict(interests=interests, center=center)
            trial(family, p, models.EmbeddingContent(emb, **p))
    elif family == "lightgcn":
        from researchhub.deep import LightGCN
        for p in LIGHTGCN_GRID:
            curve = []

            def on_epoch(epoch, model):
                """Score on validation every 5 epochs, stop when it has not improved twice."""
                if epoch % 5:
                    return False
                curve.append(ranking_metrics(model.recommend(users), val)["ndcg"].mean())
                print("  epoch", epoch, round(float(curve[-1]), 4), flush=True)
                return len(curve) > 2 and max(curve[-2:]) <= max(curve[:-2])

            if any(r["model"] == "lightgcn" and {k: v for k, v in r["params"].items() if k != "epochs"} == p
                   for r in results):
                continue
            t = time.time()
            LightGCN(epochs=60, on_epoch=on_epoch, **p).fit(train)
            results.append({"model": "lightgcn", "params": {**p, "epochs": 5 * (int(np.argmax(curve)) + 1)},
                            "val_ndcg@10": round(float(max(curve)), 5), "seconds": round(time.time() - t, 1)})
            print(results[-1], flush=True)
            path.write_text(json.dumps(results, indent=2))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main(sys.argv[1])
