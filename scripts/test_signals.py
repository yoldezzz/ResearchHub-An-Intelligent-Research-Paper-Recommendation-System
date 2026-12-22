"""Can the unused data (citations, order added, tags, opinion tags) improve the final model?

python scripts/test_signals.py embed                MiniLM vectors of title + tags + abstract
python scripts/test_signals.py gcn {val,test} {0,1} LightGCN without / with citation links between papers
python scripts/test_signals.py build {val,test}     new signals for the candidates of the hybrid
python scripts/test_signals.py try NAME...          weighted sum with new signals, cross-fitted on validation
python scripts/test_signals.py net NAME...          small neural network instead of the weighted sum, same protocol
python scripts/test_signals.py final A,B C ...      the chosen versions, once, on test

Protocol: validation researchers are cut into 3 folds. Weights are fitted on two folds and scored on the third, for the current model too.
Nothing here is used by the application. The candidates stay those of the hybrid (150 best papers of each of its six signals).
"""
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from hybrid_features import best
from researchhub import config, models
from researchhub.hybrid import Candidates
from researchhub.metrics import METRICS, ranking_metrics

DIR, OUT = config.PROCESSED / "signals", config.ROOT / "reports" / "signals.json"
load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz").tocsr()
known = lambda split: load("train") if split == "val" else load("train") + load("val")
BASE = ["als", "user_knn", "item_knn", "tfidf", "minilm"]
SIGNALS = {"citations": ["cites", "cocited"], "order": ["era", "newness"], "tags": ["tags"], "minilm_tags": ["minilm_tags"],
           "opinion": ["praised"], "gcn": ["gcn0"], "gcn_citations": ["gcn1"]}
GROUPS, FOLDS, GAIN = [12, 25], 3, 1 / np.log2(np.arange(2, 12))
if sys.platform == "win32":
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # no sleep while this process runs


def record(key, value):
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d[key] = value
    OUT.write_text(json.dumps(d, indent=1))
    print(key, json.dumps(value), flush=True)


# ------------------------------------------------------------------ new signals
def embed():
    from sentence_transformers import SentenceTransformer
    papers, tags = pd.read_parquet(config.PROCESSED / "papers.parquet"), load("tags")
    names = np.array(json.loads((config.PROCESSED / "tag_names.json").read_text(encoding="utf-8")))
    words = [", ".join(names[tags[p].indices[:20]]).replace("_", " ") for p in range(len(papers))]
    texts = [f"{t}. {w}. {a}" if w else f"{t}. {a}" for t, w, a in zip(papers.title, words, papers.abstract)]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    model.max_seq_length = 256
    t = time.time()
    np.save(DIR / "emb_minilm_tags.npy", model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32))
    print("embedded", f"{time.time() - t:.0f}s")


def gcn(split, links):
    import torch
    from researchhub import deep
    x, c = known(split), load("citations").astype(np.float32)
    if links == "1":            # the paper-paper block of the graph is filled with the citation links
        def graph(x):
            a = sparse.bmat([[None, x], [x.T, c]], format="csr", dtype=np.float32)
            d = sparse.diags((1 / np.sqrt(np.maximum(np.asarray(a.sum(1)).ravel(), 1))).astype(np.float32))
            a = (d @ a @ d).tocsr()
            return torch.sparse_csr_tensor(*(torch.from_numpy(v) for v in (a.indptr.astype(np.int64), a.indices.astype(np.int64), a.data.astype(np.float32))), size=a.shape)
        deep.normalized_graph = graph
    t, curve = time.time(), {}

    def on_epoch(e, m):
        if e % 5 == 0:
            if split == "val":
                curve[e] = round(float(ranking_metrics(m.recommend(np.arange(x.shape[0])), load("val"))["ndcg"].mean()), 5)
            print(e, curve.get(e), f"{time.time() - t:.0f}s", flush=True)
    m = deep.LightGCN(**best("lightgcn", "lightgcn"), on_epoch=on_epoch).fit(x)
    np.savez(DIR / f"gcn{links}_{split}.npz", user=m.user, item=m.item)
    rel = load(split)
    record(f"gcn{links}_{split}_alone", {"curve": curve} if split == "val" else {k: round(float(v.mean()), 4) for k, v in ranking_metrics(m.recommend(np.arange(x.shape[0])), rel).items()})


def scorers(split, x):
    c, papers = load("citations").astype(np.float32), pd.read_parquet(config.PROCESSED / "papers.parquet")
    d = sparse.diags(1 / np.sqrt(np.maximum(np.asarray(c.sum(1)).ravel(), 1)))
    direct = (d @ c @ d).tocsr()
    rows = models.normalize(c)
    shared = (rows @ rows.T).tolil()
    shared.setdiag(0)
    shared = shared.tocsr()
    yield "cites", lambda u: (x[u] @ direct).toarray()               # linked to saved papers
    yield "cocited", lambda u: (x[u] @ shared).toarray()             # has the same neighbours as saved papers
    order = papers.citeulike_id.rank().to_numpy() / len(papers)
    bins = np.minimum((order * 50).astype(int), 49)
    one = sparse.csr_matrix((np.ones(len(bins)), (np.arange(len(bins)), bins)), (len(bins), 50))
    near = np.exp(-0.5 * ((np.arange(50)[:, None] - np.arange(50)) / 3) ** 2)
    near /= near.sum(0)
    everyone = np.asarray((x @ one).sum(0)).ravel() @ near
    everyone /= everyone.sum()

    def era(u):                                                      # how much more this person saves in this period than others do
        mine = (x[u] @ one).toarray() @ near
        return np.log((mine + 5 * everyone) / ((mine.sum(1, keepdims=True) + 5) * everyone))[:, bins]
    yield "era", era
    yield "newness", lambda u: np.tile(order, (len(u), 1))
    praised = json.loads((config.ROOT / "data" / "taxonomy" / "reader_picks.json").read_text())["picks"]
    flag = np.zeros(len(papers))
    flag[[int(p) for p in praised]] = 1
    yield "praised", lambda u: np.tile(flag, (len(u), 1))
    if (DIR / "emb_minilm_tags.npy").exists():
        yield "minilm_tags", models.EmbeddingContent(np.load(DIR / "emb_minilm_tags.npy"), **best("minilm", "minilm")).fit(x).score
    for k in "01":
        if (DIR / f"gcn{k}_{split}.npz").exists():
            g = np.load(DIR / f"gcn{k}_{split}.npz")
            yield f"gcn{k}", lambda u, a=g["user"], b=g["item"]: a[u] @ b.T


def build(split):
    x, ids = known(split), np.load(config.PROCESSED / f"hybrid_{split}.npz")["ids"]
    for name, score in scorers(split, x):
        path = DIR / f"{name}_{split}.npy"
        if path.exists():
            continue
        t, z = time.time(), np.zeros(ids.shape, np.float32)
        for a in range(0, len(ids), 128):
            u = np.arange(a, min(a + 128, len(ids)))
            s = np.asarray(score(u), np.float32)
            s = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
            z[u] = np.where(ids[u] < 0, 0, np.take_along_axis(s, np.maximum(ids[u], 0), 1))
        np.save(path, z)
        print(name, split, f"{time.time() - t:.0f}s", flush=True)


# ------------------------------------------------------------------ evaluation
class Data:
    def __init__(self, split, names):
        c = Candidates.load(config.PROCESSED / f"hybrid_{split}.npz")
        self.split, self.ids, self.names, self.rel = split, c.ids, list(names), load(split)
        self.z = np.stack([c.z[..., c.names.index(n)] if n in c.names else np.load(DIR / f"{n}_{split}.npy") for n in names], -1)
        self.n = np.diff(known(split).indptr)
        self.group = np.digitize(self.n, GROUPS)
        rows = np.arange(len(self.ids))[:, None]
        self.hit = np.asarray(self.rel.toarray().astype(bool)[rows, np.maximum(self.ids, 0)]) & (self.ids >= 0)
        self.ideal = np.cumsum(GAIN)[np.minimum(np.diff(self.rel.indptr), 10) - 1]

    def top(self, score, rows):
        score = np.where(self.ids[rows] < 0, -np.inf, score)
        top = np.argpartition(-score, 10, axis=1)[:, :10]
        return np.take_along_axis(top, np.argsort(-np.take_along_axis(score, top, 1), axis=1, kind="stable"), 1)

    def ndcg(self, score, rows):
        return (np.take_along_axis(self.hit[rows], self.top(score, rows), 1) * GAIN).sum(1) / self.ideal[rows]


def start_weights(names):
    spec = json.loads((config.ROOT / "reports" / "tuning" / "hybrid_weights.json").read_text())["adaptive"]["weights"]
    return [np.array([w.get(n, 0) for n in names], np.float32) for w in spec]


def climb(d, rows, w):
    """Coordinate search from the current weights. Only newness may count negatively."""
    z = d.z[rows]
    f = lambda w: d.ndcg(z @ w, rows).mean()
    score, low = f(w), np.array([-1.0 if n == "newness" else 0.0 for n in d.names], np.float32)
    for step in (0.1, 0.04, 0.015):
        again = True
        while again:
            again = False
            for j in range(len(w)):
                for delta in (step, -step):
                    t = w.copy()
                    t[j] = max(low[j], t[j] + delta)
                    if t[j] != w[j] and (s := f(t)) > score + 1e-5:
                        score, w, again = s, t, True
    return w


def fold_of(n):
    return np.random.default_rng(config.SEED).permutation(n) % FOLDS


def compare(key, value, base):
    d, rng = value - base, np.random.default_rng(config.SEED)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    record(key, {"val_ndcg@10": round(float(value.mean()), 5), "current": round(float(base.mean()), 5), "gain": round(float(d.mean()), 5),
                 "gain_ci95": np.quantile(boot, [0.025, 0.975]).round(5).tolist(), "gain_by_group": [round(float(d[g].mean()), 5) for g in groups_of(len(d))]})


def groups_of(n):
    g = np.digitize(np.diff(known("val").indptr), GROUPS)
    return [g == k for k in range(3)]


def cross_fit(names):
    d = Data("val", names)
    fold, out = fold_of(len(d.ids)), np.zeros(len(d.ids))
    for g, w in enumerate(start_weights(names)):
        for f in range(FOLDS):
            a, b = (np.flatnonzero((d.group == g) & (fold != f)), np.flatnonzero((d.group == g) & (fold == f)))
            out[b] = d.ndcg(d.z[b] @ climb(d, a, w), b)
    return out


def baseline():
    path = DIR / "current_val.npy"
    if not path.exists():
        np.save(path, cross_fit(BASE))
    return np.load(path)


def columns(names):
    return BASE + [c for n in names for c in SIGNALS[n]]


def attempt(names):
    t = time.time()
    compare("sum: " + " + ".join(names), cross_fit(columns(names)), baseline())
    print(f"{time.time() - t:.0f}s", flush=True)


# ------------------------------------------------------------------ small neural network
def shortlist(d, m=150):
    """Keep the m best candidates of the current model, which makes training several times faster."""
    w = np.zeros((3, len(d.names)), np.float32)
    w[:, :len(BASE)] = start_weights(BASE)
    score = np.where(d.ids < 0, -np.inf, np.einsum("umc,uc->um", d.z, w[d.group]))
    top = np.argpartition(-score, m, axis=1)[:, :m]
    d.current = np.take_along_axis(score, top, 1)
    d.ids, d.hit, d.z = np.take_along_axis(d.ids, top, 1), np.take_along_axis(d.hit, top, 1), np.take_along_axis(d.z, top[..., None], 1)
    return d


def net_inputs(d):
    n = np.log(d.n)[:, None, None] * np.ones((*d.ids.shape, 1), np.float32)
    pop = np.log1p(np.asarray(known(d.split).sum(0)).ravel())[np.maximum(d.ids, 0)][..., None]
    return np.concatenate([np.sign(d.z) * np.log1p(np.abs(d.z)), n - 3, (pop - 2.5)], -1).astype(np.float32)


def fit_net(d, x, rows, seed, epochs=12):
    """Two hidden layers score every candidate from all its signals. Loss: softmax over the candidates of a researcher."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    f = torch.nn.Sequential(torch.nn.Linear(x.shape[-1], 48), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(48, 24), torch.nn.GELU(), torch.nn.Linear(24, 1))
    opt = torch.optim.AdamW(f.parameters(), 3e-3, weight_decay=1e-3)
    rows = rows[d.hit[rows].any(1)]
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=epochs * (len(rows) // 128 + 1))
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(rows), len(rows) // 128 + 1):
            s = f(torch.from_numpy(x[b])).squeeze(-1).masked_fill(torch.from_numpy(d.ids[b] < 0), -1e9)
            hit = torch.from_numpy(d.hit[b]).float()
            loss = -(torch.log_softmax(s, 1) * hit).sum(1).div(hit.sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
    f.eval()

    def score(x):
        with torch.no_grad():
            return np.concatenate([f(torch.from_numpy(x[i:i + 256])).squeeze(-1).numpy() for i in range(0, len(x), 256)])
    return score


def net(names):
    d, t = shortlist(Data("val", columns(names))), time.time()
    x, fold, out = net_inputs(d), fold_of(len(d.ids)), np.zeros(len(d.ids))
    for f in range(FOLDS):
        b = np.flatnonzero(fold == f)
        s = sum(fit_net(d, x, np.flatnonzero(fold != f), seed)(x[b]) for seed in range(3))
        out[b] = d.ndcg(s, b)
        print("fold", f, f"{time.time() - t:.0f}s", flush=True)
    np.save(DIR / f"net_{'_'.join(names) or 'same'}_val.npy", out)
    compare("net: " + (" + ".join(names) or "same data as the current model"), out, baseline())
    print(f"{time.time() - t:.0f}s", flush=True)


def final(*versions):
    """Each version is a comma-separated list of new signals. The network learns from all validation answers, with signals computed
    from train only; it then ranks with signals computed from train + validation. Test answers are only used for the scores."""
    rel, rng = load("test"), np.random.default_rng(config.SEED)
    current = ranking_metrics(np.load(config.PROCESSED / "test_recs" / "hybrid_adaptive.npy"), rel)
    out = {"current": {k: round(float(current[k].mean()), 4) for k in METRICS}}
    for version in versions:
        names = [n for n in version.split(",") if n]
        a, b = (shortlist(Data(s, columns(names))) for s in ("val", "test"))
        xa, xb, everyone = net_inputs(a), net_inputs(b), np.arange(len(a.ids))
        s = sum(fit_net(a, xa, everyone, seed)(xb) for seed in range(3))
        recs = np.take_along_axis(b.ids, b.top(s, everyone), 1)
        assert known("test")[np.repeat(everyone, 10), recs.ravel()].sum() == 0
        np.save(DIR / f"recs_{version.replace(',', '_') or 'same'}.npy", recs)
        m = ranking_metrics(recs, rel)
        d = m["ndcg"] - current["ndcg"]
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        out[version or "same data"] = {**{k: round(float(m[k].mean()), 4) for k in METRICS}, "ndcg_gain": round(float(d.mean()), 4),
                                       "ndcg_gain_ci95": np.quantile(boot, [0.025, 0.975]).round(4).tolist(), "coverage": round(len(np.unique(recs)) / rel.shape[1], 3)}
        print(version, out[version or "same data"], flush=True)
    record("TEST", out)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"embed": embed, "gcn": gcn, "build": build, "try": lambda *a: attempt(a), "net": lambda *a: net(a), "final": final}[cmd](*args)
