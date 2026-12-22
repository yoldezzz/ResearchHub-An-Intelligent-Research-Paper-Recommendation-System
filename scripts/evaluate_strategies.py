"""Experiments for the advanced strategies.

Usage: python scripts/evaluate_strategies.py {diversity,coldstart,preferences,places,dislikes,trends,discovery}
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, models, strategies as st
from researchhub.metrics import ranking_metrics

load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz")
topic_table = lambda: pd.read_csv(config.ROOT / "data" / "taxonomy" / "paper_topics.csv")
topic_info = lambda: json.loads((config.ROOT / "data" / "taxonomy" / "topics.json").read_text(encoding="utf-8"))


def save(name, result):
    (config.ROOT / "reports" / f"strategy_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


def diversity(pool=100, sample=2000):
    """MMR on the hybrid. The trade-off is chosen on validation, then measured on test."""
    from researchhub.hybrid import Candidates
    spec = json.loads((config.ROOT / "reports" / "tuning" / "hybrid_weights.json").read_text())["adaptive"]
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    emb = models.EmbeddingContent(np.load(config.PROCESSED / "emb_minilm.npy")).emb
    tfidf, _ = models.tfidf_features(papers)      # diversity is measured with other vectors than MMR uses
    topic = topic_table().topic.to_numpy()
    users = np.random.default_rng(config.SEED).choice(5551, sample, replace=False)

    def measure(split, trades):
        known = load("train") if split == "val" else load("train") + load("val")
        c, rel = Candidates.load(config.PROCESSED / f"hybrid_{split}.npz"), load(split)[users]
        w = np.array([[g.get(n, 0) for n in c.names] for g in spec["weights"]], np.float32)
        group = np.digitize(np.diff(known.indptr), spec["groups"][1:-1])
        lists = {t: [] for t in trades}
        for u in users:
            ok = c.ids[u] >= 0
            ids, s = c.ids[u][ok], c.z[u][ok] @ w[group[u]]
            top = np.argsort(-s, kind="stable")[:pool]
            for t in trades:
                lists[t].append(ids[top][st.mmr(s[top], emb[ids[top]], 10, t)])
        out = {}
        for t, recs in lists.items():
            recs = np.array(recs)
            sims = [(lambda v: (v @ v.T).toarray()[np.triu_indices(10, 1)].mean())(tfidf[r]) for r in recs]
            m = ranking_metrics(recs, rel)
            out[t] = {"ndcg": round(float(m["ndcg"].mean()), 4), "recall": round(float(m["recall"].mean()), 4),
                      "diversity": round(float(1 - np.mean(sims)), 4),
                      "topics_in_list": round(float(np.mean([len(set(topic[r])) for r in recs])), 2)}
        return out

    trades = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3]
    val = measure("val", trades)
    chosen = min(t for t in trades if val[t]["ndcg"] >= 0.95 * val[1.0]["ndcg"])
    save("diversity", {"rule": "most diverse setting that keeps 95% of validation NDCG", "chosen_trade": chosen,
                       "validation": val, "test": measure("test", trades)})


def coldstart(n_new=500):
    """Researchers removed from training entirely, then introduced as new users."""
    from researchhub.engine import Engine
    known, test, topic = load("train") + load("val"), load("test"), topic_table().topic.to_numpy()
    rng = np.random.default_rng(config.SEED)
    new = np.sort(rng.choice(known.shape[0], n_new, replace=False))
    old = np.setdiff1d(np.arange(known.shape[0]), new)
    engine = Engine(known[old], "coldstart")
    lists = {k: [] for k in ("popular papers", "picks 3 topics", "saves 1 paper", "saves 3 papers", "saves 5 papers",
                             "3 topics + 3 papers", "full history")}
    for u in new:
        h = rng.permutation(known[u].indices)
        t, c = np.unique(topic[h], return_counts=True)
        favourite = t[np.argsort(-c, kind="stable")[:3]]   # stands for the topics the person would tick
        lists["popular papers"].append(st.popular(engine.popularity, k=10))
        lists["picks 3 topics"].append(st.popular_in_topics(engine.popularity, topic, favourite, k=10))
        for n in (1, 3, 5):
            s = engine.prepare(h[:n])
            lists[f"saves {n} paper{'s' * (n > 1)}"].append(engine.ranking(s)[:10])
            if n == 3:
                boosted = s.total + 1.0 * np.isin(topic, favourite)
                r = engine.ranking(s)
                lists["3 topics + 3 papers"].append(r[np.argsort(-boosted[r], kind="stable")][:10])
        lists["full history"].append(engine.ranking(engine.prepare(h))[:10])
    rows = {}
    for name, recs in lists.items():
        m = ranking_metrics(np.array(recs), test[new])
        rows[name] = {k: round(float(m[k].mean()), 4) for k in ("ndcg", "recall", "precision", "mrr")}
        rows[name]["with_a_hit"] = round(float((m["precision"] > 0).mean()), 3)
    save("coldstart", {"new_researchers": n_new, "results": rows})


def preferences(n_new=500):
    """How much should the topics chosen at sign-up count, once some papers are saved?
    The strength is chosen on half of the new researchers and measured on the other half."""
    from researchhub.engine import Engine
    known, test, topic = load("train") + load("val"), load("test"), topic_table().topic.to_numpy()
    rng = np.random.default_rng(config.SEED)
    new = np.sort(rng.choice(known.shape[0], n_new, replace=False))      # the same people as in coldstart()
    engine = Engine(known[np.setdiff1d(np.arange(known.shape[0]), new)], "coldstart")
    strengths, sizes = [0, 0.5, 1, 1.5, 2, 3, 4], [1, 3, 5, 10]
    score = np.full((len(sizes), len(strengths), n_new), np.nan)
    for i, u in enumerate(new):
        h = rng.permutation(known[u].indices)
        t, c = np.unique(topic[h], return_counts=True)
        chosen = np.isin(topic, t[np.argsort(-c, kind="stable")[:3]])    # stands for the topics the person would tick
        for a, n in enumerate(sizes):
            if len(h) <= n:
                continue
            s = engine.prepare(h[:n])
            ranked = np.array([np.argsort(-np.where(s.blocked, -np.inf, s.total + b * chosen), kind="stable")[:10] for b in strengths])
            score[a, :, i] = ranking_metrics(ranked, test[np.full(len(strengths), u)])["ndcg"]
    tune = rng.permutation(n_new) < n_new // 2
    out = {}
    for a, n in enumerate(sizes):
        val, final = np.nanmean(score[a][:, tune], 1), score[a][:, ~tune]
        b = int(np.argmax(val))
        d = (final[b] - final[0])[~np.isnan(final[0])]
        boot = rng.choice(d, (4000, len(d))).mean(1)
        out[n] = {"tuning_ndcg": dict(zip(map(str, strengths), val.round(4).tolist())), "chosen": strengths[b], "people": len(d),
                  "without": round(float(np.nanmean(final[0])), 4), "with": round(float(np.nanmean(final[b])), 4),
                  "gain_95%": np.percentile(boot, [2.5, 97.5]).round(4).tolist(),
                  "all_final": dict(zip(map(str, strengths), np.nanmean(final, 1).round(4).tolist()))}
    save("preferences", {"saved_papers": out})


def places(n_new=500):
    """What do the places kept for followed topics cost? Five places, as in the application below 12 saved papers.
    Same new researchers as in coldstart()."""
    from researchhub.engine import PREFERENCE, Engine
    known, test, topic = load("train") + load("val"), load("test"), topic_table().topic.to_numpy()
    rng = np.random.default_rng(config.SEED)
    new = np.sort(rng.choice(known.shape[0], n_new, replace=False))
    engine = Engine(known[np.setdiff1d(np.arange(known.shape[0]), new)], "coldstart")
    out = {}
    for n in (3, 10):
        users, base, kept, changed = [], [], [], 0
        for u in new:
            h = rng.permutation(known[u].indices)
            if len(h) <= n:
                continue
            t, c = np.unique(topic[h], return_counts=True)
            chosen = t[np.argsort(-c, kind="stable")[:3]]
            s = engine.prepare(h[:n], topics=chosen)
            r = np.argsort(-np.where(s.blocked, -np.inf, s.total), kind="stable")[:2000]
            new_list, extra = st.keep_places(r[:10], r, topic, chosen)
            users.append(u), base.append(r[:10]), kept.append(new_list)
            changed += bool(extra)
        a, b = (ranking_metrics(np.array(x), test[users])["ndcg"] for x in (base, kept))
        boot = rng.choice(b - a, (4000, len(a))).mean(1)
        out[n] = {"people": len(users), "lists_changed_%": round(100 * changed / len(users), 1), "without": round(float(a.mean()), 4),
                  "with": round(float(b.mean()), 4), "difference_95%": np.percentile(boot, [2.5, 97.5]).round(4).tolist()}
    save("places", {"strength": PREFERENCE, "saved_papers": out})


def dislikes(n_new=500, refused=3):
    """Does pushing down papers similar to refused ones harm the list? The dataset has no dislikes: the refused papers
    are simulated by the first recommendations that the person never saved. Same new researchers as in coldstart()."""
    from researchhub.engine import Engine
    known, test = load("train") + load("val"), load("test")
    rng = np.random.default_rng(config.SEED)
    new = np.sort(rng.choice(known.shape[0], n_new, replace=False))
    engine = Engine(known[np.setdiff1d(np.arange(known.shape[0]), new)], "coldstart")
    strengths, sizes = [0, 1, 2, 3, 5, 8], (3, 10)
    tune, out = rng.permutation(n_new) < n_new // 2, {}
    for n in sizes:
        ndcg, close = np.full((len(strengths), n_new), np.nan), np.full((len(strengths), n_new), np.nan)
        for i, u in enumerate(new):
            h = rng.permutation(known[u].indices)
            if len(h) <= n:
                continue
            s = engine.prepare(h[:n])
            hybrid, seen = s.total, set(test[u].indices) | set(h)
            top = np.argsort(-np.where(s.blocked, -np.inf, hybrid), kind="stable")[:2000]
            no = [int(p) for p in top if p not in seen][:refused]
            push, blocked = engine.closeness(no, h[:n]), s.blocked.copy()
            blocked[no] = True
            lists = np.array([np.argsort(-np.where(blocked, -np.inf, hybrid - b * push), kind="stable")[:10] for b in strengths])
            ndcg[:, i] = ranking_metrics(lists, test[np.full(len(strengths), u)])["ndcg"]
            close[:, i] = (push[lists] > 0).mean(1) * 10
        final = ndcg[:, ~tune]
        ok = ~np.isnan(final[0])
        rows = {}
        for j, b in enumerate(strengths):
            boot = rng.choice((final[j] - final[0])[ok], (4000, ok.sum())).mean(1)
            rows[b] = {"tuning_ndcg": round(float(np.nanmean(ndcg[j][tune])), 4), "ndcg": round(float(np.nanmean(final[j])), 4),
                       "difference_95%": np.percentile(boot, [2.5, 97.5]).round(4).tolist(), "similar_to_refused_in_10": round(float(np.nanmean(close[j])), 2)}
        out[n] = {"people": int(ok.sum()), "strengths": rows}
    save("dislikes", {"refused_papers": refused, "saved_papers": out})


def trends(bins=40, holdout=8):
    """Rolling one-step forecasts of topic shares on the most recent slices, then the current trends."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    papers, topic, info = pd.read_parquet(config.PROCESSED / "papers.parquet"), topic_table().topic.to_numpy(), topic_info()
    counts = st.topic_shares(papers.citeulike_id.to_numpy(), topic, len(info), bins)
    y = counts / counts.sum(1, keepdims=True)

    def linear(h, n=8):
        t = np.arange(n)
        return np.polyval(np.polyfit(t, h[-n:], 1), n)

    def holt(h):
        out = []
        for s in h.T:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ExponentialSmoothing(s, trend="add", damped_trend=True, initialization_method="estimated").fit()
            out.append(fit.forecast(1)[0])
        return np.array(out)

    methods = {"last value": lambda h: h[-1], "mean of all": lambda h: h.mean(0), "mean of last 4": lambda h: h[-4:].mean(0),
               "linear trend (last 8)": linear, "exponential smoothing 0.3": lambda h: st.smooth(h, 0.3),
               "exponential smoothing 0.5": lambda h: st.smooth(h, 0.5), "Holt damped trend": holt}
    steps = range(bins - holdout, bins)
    err = {name: np.array([np.abs(np.clip(f(y[:t]), 0, 1) - y[t]) for t in steps]) for name, f in methods.items()}
    mae = {k: round(float(v.mean() * 100), 4) for k, v in err.items()}
    best = min(mae, key=mae.get)
    fast = np.argsort(-np.abs(y[-holdout:].mean(0) - y[-2 * holdout:-holdout].mean(0)))[:10]
    forecast = np.clip(methods[best](y), 0, 1)
    m = st.momentum(counts)
    row = lambda i: {"topic": int(i), "name": info[i]["name"], "before_%": round(100 * float(m["before"][i]), 2),
                     "recent_%": round(100 * float(m["recent"][i]), 2), "growth": round(float(m["growth"][i]), 2),
                     "q_value": float(f"{m['q'][i]:.2g}"), "forecast_%": round(100 * float(forecast[i]), 2),
                     # for display: mean of each slice and the two before it
                     "series_%": [round(100 * float(y[max(0, b - 2):b + 1, i].mean()), 2) for b in range(bins)]}
    rising = [i for i in np.argsort(-m["z"]) if m["q"][i] < 0.05 and m["z"][i] > 0]
    falling = [i for i in np.argsort(m["z"]) if m["q"][i] < 0.05 and m["z"][i] < 0]
    np.save(config.PROCESSED / "topic_shares.npy", y)
    save("trends", {"slices": bins, "papers_per_slice": int(counts[0].sum()), "forecast_steps": holdout,
                    "mae_percentage_points": mae, "best": best,
                    "mae_on_10_fastest_changing_topics": {k: round(float(v[:, fast].mean() * 100), 4) for k, v in err.items()},
                    "rising": [row(i) for i in rising], "falling": [row(i) for i in falling]})


def discovery(n_test=1500):
    """Hide every paper of one topic a researcher reads, then try to recover that topic."""
    x, topic = load("train") + load("val"), topic_table().topic.to_numpy()
    centres = np.load(config.PROCESSED / "topic_centres.npy")
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(x.shape[0])
    tune, test, fit = order[:n_test], order[n_test:2 * n_test], order[2 * n_test:]
    model = st.TopicDiscovery(x[fit], topic, centres)

    def cases(users):
        for u in users:
            h = x[u].indices
            t, c = np.unique(topic[h], return_counts=True)
            minor = t[(c >= 2) & (c < c.max())]       # a real but secondary interest, not a single stray paper
            if len(minor):
                hidden = rng.choice(minor)
                yield h[topic[h] != hidden], hidden

    def rank_of(score, hidden):
        return 1 + int((score > score[hidden]).sum())

    def summary(ranks):
        r = np.array(ranks)
        return {"hit@3": round(float((r <= 3).mean()), 3), "hit@5": round(float((r <= 5).mean()), 3),
                "mrr": round(float((1 / r).mean()), 3)}

    tuning = list(cases(tune))
    weights = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
    val = {w: summary([rank_of(model.score(h, w), t) for h, t in tuning])["mrr"] for w in weights}
    best = max(val, key=val.get)
    final = list(cases(test))
    ranks = {"random topic": [], "most read topics": [], "closest text only": [], "co-reading only": [], "combined": []}
    for h, t in final:
        seen = np.isin(np.arange(60), topic[h])
        block = lambda s: np.where(seen, -np.inf, s)
        ranks["random topic"].append(rank_of(block(rng.random(60)), t))
        ranks["most read topics"].append(rank_of(block(model.readers), t))
        ranks["closest text only"].append(rank_of(model.score(h, 1.0), t))
        ranks["co-reading only"].append(rank_of(model.score(h, 0.0), t))
        ranks["combined"].append(rank_of(model.score(h, best), t))
    save("discovery", {"cases": len(final), "text_weight": best, "validation_mrr": val,
                       "test": {k: summary(v) for k, v in ranks.items()}})


if __name__ == "__main__":
    globals()[sys.argv[1]]()
