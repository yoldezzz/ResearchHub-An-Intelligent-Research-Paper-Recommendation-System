"""Collect hybrid candidates and scores.

Usage: python scripts/hybrid_features.py {val,test}
val:  components fitted on train.   test: components fitted on train + validation.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, hybrid, models


def best(family, name):
    trials = json.loads((config.ROOT / "reports" / "tuning" / f"{family}.json").read_text())
    return max((r for r in trials if r["model"] == name), key=lambda r: r["val_ndcg@10"])["params"]


def components(x):
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    tags = sparse.load_npz(config.PROCESSED / "tags.npz")
    c, t = best("content", "content"), best("content", "content_tags")
    yield "als", models.ImplicitALS(**best("als", "als"))
    yield "user_knn", models.UserKNN(**best("knn", "user_knn"))
    yield "item_knn", models.ItemKNN(**best("knn", "item_knn"))
    yield "tfidf", models.ContentBased(models.tfidf_features(papers, ngrams=c["ngrams"])[0])
    yield "minilm", models.EmbeddingContent(np.load(config.PROCESSED / "emb_minilm.npy"), **best("minilm", "minilm"))
    # tags alone, so that their contribution (and possible leakage) can be isolated
    yield "tags", models.ContentBased(models.normalize(models.TfidfTransformer().fit_transform(tags)).astype(np.float32))


def main(split):
    load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz")
    x = load("train") if split == "val" else load("train") + load("val")
    fitted, t = {}, time.time()
    for name, model in components(x):
        fitted[name] = model.fit(x)
        print(name, "fitted", f"{time.time() - t:.0f}s", flush=True)
    c = hybrid.collect(fitted, np.arange(x.shape[0]))
    c.save(config.PROCESSED / f"hybrid_{split}.npz")
    print("candidates per user:", (c.ids >= 0).sum(1).mean().round(0), c.z.shape, f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
