"""Paired model comparisons on the test split, from the lists cached by evaluate.py.

Prints 95% bootstrap intervals of NDCG@10 differences, and how many correct papers the
content models find that matrix factorization misses.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config
from researchhub.metrics import ranking_metrics

test = sparse.load_npz(config.PROCESSED / "test.npz")
recs = {n: np.load(config.PROCESSED / "test_recs" / f"{n}.npy")
        for n in ("content", "minilm", "specter", "lightgcn", "user_knn", "als")}
ndcg = {n: ranking_metrics(r, test)["ndcg"] for n, r in recs.items()}
rng = np.random.default_rng(config.SEED)
for a, b in (("minilm", "content"), ("minilm", "specter"), ("content", "specter"), ("lightgcn", "user_knn")):
    d = ndcg[a] - ndcg[b]
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    print(f"{a} - {b}: {d.mean():+.4f}, 95% CI {np.quantile(boot, [0.025, 0.975]).round(4)}")

hits = {n: {(u, i) for u, r in enumerate(recs[n]) for i in r if test[u, i] > 0}
        for n in ("als", "content", "minilm")}
for n in ("content", "minilm"):
    print(f"{n}: {len(hits[n] - hits['als'])} of its {len(hits[n])} correct papers are missed by als")
