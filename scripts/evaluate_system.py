"""Beyond accuracy: coverage, diversity, novelty, speed, memory and scalability.

Usage: python scripts/evaluate_system.py {quality,speed,scale}
quality uses the top-10 lists cached by evaluate.py and tune_hybrid.py.
speed and scale time real models: run them alone on an idle, plugged-in machine.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybrid_features import components
from researchhub import config, hybrid, models
from researchhub.metrics import ranking_metrics

load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz")
save = lambda name, d: (config.ROOT / "reports" / f"system_{name}.json").write_text(json.dumps(d, indent=2))


def quality():
    known, test = load("train") + load("val"), load("test")
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    f, _ = models.tfidf_features(papers)
    n_known = np.diff(known.indptr)
    pop = np.asarray(known.sum(0)).ravel()
    info = -np.log2(np.maximum(pop, 1) / known.shape[0])  # rarely saved paper = more novel
    rows = {}
    for path in sorted((config.PROCESSED / "test_recs").glob("*.npy")):
        recs = np.load(path)
        u, k = recs.shape
        v = f[recs.ravel()]
        total = sparse.csr_matrix((np.ones(u * k, np.float32), (np.repeat(np.arange(u), k), np.arange(u * k)))) @ v
        # sum of all pairwise cosines = (|sum|^2 - k) / 2 because every row has norm 1
        pair_sum = (np.asarray(total.multiply(total).sum(1)).ravel() - k) / 2
        counts = np.sort(np.bincount(recs.ravel(), minlength=test.shape[1]))
        gini = 1 - 2 * np.sum((np.cumsum(counts) / counts.sum())) / len(counts) + 1 / len(counts)
        ndcg = ranking_metrics(recs, test)["ndcg"]
        rows[path.stem] = {
            "ndcg": round(float(ndcg.mean()), 4),
            "coverage": round(len(np.unique(recs)) / test.shape[1], 4),
            "exposure_gini": round(float(gini), 4),
            "diversity": round(float(1 - (pair_sum / (k * (k - 1) / 2)).mean()), 4),
            "novelty_bits": round(float(info[recs].mean()), 3),
            "ndcg_by_known_bookmarks": {
                name: round(float(ndcg[(n_known >= lo) & (n_known < hi)].mean()), 4)
                for name, lo, hi in (("<=12", 0, 13), ("13-25", 13, 26), ("26-60", 26, 61), (">60", 61, 10**9))}}
        print(path.stem, rows[path.stem], flush=True)
    save("quality", rows)


def megabytes(model):
    """Memory of the arrays needed to serve, without the shared bookmark matrix."""
    total = 0
    for name, v in vars(model).items():
        if name == "x":
            continue
        if isinstance(v, np.ndarray):
            total += v.nbytes
        elif sparse.issparse(v):
            total += v.data.nbytes + v.indices.nbytes + v.indptr.nbytes
    return total / 1e6


def timing(recommend, n_users, singles=60, group=256):
    rng = np.random.default_rng(0)
    recommend(np.array([0]))
    ms = []
    for u in rng.choice(n_users, singles, replace=False):
        t = time.perf_counter()
        recommend(np.array([u]))
        ms.append(1000 * (time.perf_counter() - t))
    t = time.perf_counter()
    recommend(rng.choice(n_users, group, replace=False))
    return {"median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.quantile(ms, 0.95)), 1),
            "users_per_second_batched": round(group / (time.perf_counter() - t), 1)}


def speed():
    x = load("train") + load("val")
    rows, fitted = {}, {}
    for name, model in components(x):
        t = time.perf_counter()
        fitted[name] = model.fit(x)
        rows[name] = {"fit_seconds": round(time.perf_counter() - t, 1), "memory_mb": round(megabytes(model), 1),
                      **timing(model.recommend, x.shape[0])}
        print(name, rows[name], flush=True)
    tuned = json.loads((config.ROOT / "reports" / "tuning" / "hybrid_weights.json").read_text())
    for version in ("two_way", "full"):
        used = {n: fitted[n] for n, w in tuned[version]["weights"].items() if w > 0}
        w = np.array([tuned[version]["weights"][n] for n in used])
        rows[f"hybrid_{version}"] = {
            "fit_seconds": round(sum(rows[n]["fit_seconds"] for n in used), 1),
            "memory_mb": round(sum(rows[n]["memory_mb"] for n in used), 1),
            **timing(lambda u: hybrid.fuse_scores(hybrid.collect(used, u), w), x.shape[0])}
        print(version, rows[f"hybrid_{version}"], flush=True)
    save("speed", rows)


def scale():
    """Fit and serve on random subsets of researchers and papers."""
    x = load("train") + load("val")
    rng, rows = np.random.default_rng(config.SEED), []
    for share in (0.25, 0.5, 1.0):
        u = np.sort(rng.choice(x.shape[0], int(share * x.shape[0]), replace=False))
        i = np.sort(rng.choice(x.shape[1], int(share * x.shape[1]), replace=False))
        sub = x[u][:, i]
        sub = sub[np.diff(sub.indptr) > 0]
        for name, model in (("als", models.ImplicitALS(400, 0.01, 0.003)), ("user_knn", models.UserKNN(50, 0, True)),
                            ("item_knn", models.ItemKNN(800, 10, True))):
            t = time.perf_counter()
            model.fit(sub)
            rows.append({"model": name, "share": share, "users": sub.shape[0], "papers": sub.shape[1],
                         "bookmarks": int(sub.nnz), "fit_seconds": round(time.perf_counter() - t, 2),
                         "memory_mb": round(megabytes(model), 1), **timing(model.recommend, sub.shape[0])})
            print(rows[-1], flush=True)
    save("scale", rows)


if __name__ == "__main__":
    {"quality": quality, "speed": speed, "scale": scale}[sys.argv[1]]()
