"""Choose the hybrid on VALIDATION and score the chosen versions once on TEST.

Usage: python scripts/tune_hybrid.py {tune,test}
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config
from researchhub.hybrid import Candidates, fuse_ranks, fuse_scores, rank_table
from researchhub.metrics import METRICS, ranking_metrics

TUNED = config.ROOT / "reports" / "tuning" / "hybrid_weights.json"
load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz")
# Which components each version may use. "tags" is separate because of possible leakage.
VERSIONS = {
    "two_way": ["als", "tfidf"],                                   # the simplest hybrid
    "collaborative_only": ["als", "user_knn", "item_knn"],         # ablation: does text matter?
    "full": ["als", "user_knn", "item_knn", "tfidf", "minilm"],
    "full_tags": ["als", "user_knn", "item_knn", "tfidf", "minilm", "tags"],
}
GROUPS = [0, 12, 25, 10**9]  # adaptive version: researchers by number of known bookmarks


def weights_vector(names, w):
    return np.array([w.get(n, 0.0) for n in names], np.float32)


def search(names, allowed, evaluate, starts=60, refine=2):
    """Random mixes first, then coordinate search from the best ones.

    A component whose weight reached zero is tried again, otherwise the search could never
    recover from dropping it too early.
    """
    rng = np.random.default_rng(config.SEED)
    vec = lambda w: weights_vector(names, dict(zip(allowed, w)))
    pool = [np.ones(len(allowed)) / len(allowed), *rng.dirichlet(np.full(len(allowed), 0.8), starts)]
    pool = sorted(((evaluate(vec(w)), i, w) for i, w in enumerate(pool)), reverse=True)[:refine]
    best, best_w = -1, None
    for score, _, w in pool:
        for step in (0.10, 0.04, 0.015):
            improved = True
            while improved:
                improved = False
                for j in range(len(allowed)):
                    for delta in (step, -step):
                        t = w.copy()
                        t[j] = max(0, t[j] + delta)
                        if t.sum() == 0:
                            continue
                        t /= t.sum()
                        s = evaluate(vec(t))
                        if s > score + 1e-5:
                            score, w, improved = s, t, True
        if score > best:
            best, best_w = score, w
    return {n: round(float(v), 3) for n, v in zip(allowed, best_w)}, float(best)


def subset(c, rows):
    return Candidates(c.ids[rows], c.z[rows], c.names)


def tune():
    c, val = Candidates.load(config.PROCESSED / "hybrid_val.npz"), load("val")
    lookup = np.hstack([val.toarray().astype(bool), np.zeros((val.shape[0], 1), bool)])  # id -1 -> False
    gain = 1 / np.log2(np.arange(2, 12))
    ideal = np.cumsum(gain)[np.minimum(np.diff(val.indptr), 10) - 1]

    def ndcg(recs, rows=np.arange(val.shape[0])):
        """Same as metrics.ranking_metrics, with the relevance table prepared once."""
        return float(((lookup[rows[:, None], recs] * gain).sum(1) / ideal[rows]).mean())

    probe = fuse_scores(c, np.ones(len(c.names)))
    assert abs(ndcg(probe) - ranking_metrics(probe, val)["ndcg"].mean()) < 1e-9
    out = {}
    for version, allowed in VERSIONS.items():
        w, s = search(c.names, allowed, lambda v: ndcg(fuse_scores(c, v)))
        out[version] = {"fusion": "score", "weights": w, "val_ndcg@10": round(s, 5)}
        print(version, out[version], flush=True)
        TUNED.write_text(json.dumps(out, indent=2))
    ranks = rank_table(c)
    best = max(((k, *search(c.names, VERSIONS["full"], lambda v, k=k: ndcg(fuse_ranks(c, ranks, v, k))))
                for k in (10, 60)), key=lambda t: t[2])
    out["rank_fusion"] = {"fusion": "rank", "constant": best[0], "weights": best[1], "val_ndcg@10": round(best[2], 5)}
    print("rank_fusion", out["rank_fusion"], flush=True)
    n_known, per_group, total = np.diff(load("train").indptr), [], 0
    for lo, hi in zip(GROUPS, GROUPS[1:]):
        rows = np.flatnonzero((n_known >= lo) & (n_known < hi))
        g = subset(c, rows)
        w, s = search(c.names, VERSIONS["full"], lambda v: ndcg(fuse_scores(g, v), rows))
        per_group.append(w)
        total += s * len(rows)
        print("  group", lo, hi, len(rows), w, round(s, 4), flush=True)
    out["adaptive"] = {"fusion": "score", "groups": GROUPS, "weights": per_group,
                       "val_ndcg@10": round(total / len(n_known), 5)}
    print("adaptive", out["adaptive"]["val_ndcg@10"])
    TUNED.write_text(json.dumps(out, indent=2))


def recommend(c, spec, n_known):
    if "groups" in spec:
        g = np.digitize(n_known, spec["groups"][1:-1])
        return fuse_scores(c, np.stack([weights_vector(c.names, w) for w in spec["weights"]])[g])
    w = weights_vector(c.names, spec["weights"])
    return fuse_ranks(c, rank_table(c), w, spec["constant"]) if spec["fusion"] == "rank" else fuse_scores(c, w)


def test():
    c, rel, known = Candidates.load(config.PROCESSED / "hybrid_test.npz"), load("test"), load("train") + load("val")
    assert known.multiply(rel).nnz == 0
    n_known = np.diff(known.indptr)
    als = np.load(config.PROCESSED / "test_recs" / "als.npy")
    base = ranking_metrics(als, rel)["ndcg"]
    rng, rows = np.random.default_rng(config.SEED), {}
    for version, spec in json.loads(TUNED.read_text()).items():
        recs = recommend(c, spec, n_known)
        assert known[np.repeat(np.arange(len(recs)), 10), recs.ravel()].sum() == 0
        np.save(config.PROCESSED / "test_recs" / f"hybrid_{version}.npy", recs)
        m = ranking_metrics(recs, rel)
        d = m["ndcg"] - base
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        rows[version] = {**{k: round(float(m[k].mean()), 4) for k in METRICS},
                         "gain_over_als_ci95": np.quantile(boot, [0.025, 0.975]).round(4).tolist()}
        print(version, rows[version])
    (config.ROOT / "reports" / "results_hybrid.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    {"tune": tune, "test": test}[sys.argv[1]]()
