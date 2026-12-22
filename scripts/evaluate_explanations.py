"""Check the serving engine and its explanations on held-out data.

1. accuracy  the engine (which recomputes everything from a history) must match the evaluated hybrid
2. coverage  how many recommendations get a specific, model-based reason
3. fidelity  deletion test: removing the saved papers named in an explanation must lower the score of
             the recommended paper more than removing the same number of other saved papers
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config
from researchhub.engine import Engine
from researchhub.explain import explain
from researchhub.metrics import ranking_metrics


def main(n_users=800, n_fidelity=250):
    load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz")
    known, test = load("train") + load("val"), load("test")
    engine = Engine(known, "eval")
    rng = np.random.default_rng(config.SEED)
    users = rng.choice(known.shape[0], n_users, replace=False)
    recs, rules, n_model, drops = [], Counter(), [], []
    for i, u in enumerate(users):
        h = known[u].indices
        state = engine.prepare(h, exclude_user=u)
        top = engine.recommend(state, 10)
        recs.append([r.paper for r in top])
        for r in top:
            reasons = explain(engine, state, r)
            rules.update({x.rule for x in reasons})
            n_model.append(sum(x.kind == "model" for x in reasons))
        if i < n_fidelity:
            r = top[0]
            named = sorted({p for x in explain(engine, state, r, supporting=False) for p in x.papers})
            others = np.setdiff1d(h, named)
            if named and len(others) >= len(named):
                without = lambda gone: engine.prepare(np.setdiff1d(h, gone), exclude_user=u)
                # keep the same weights, otherwise crossing an activity group would change the score too
                score = lambda s: float(state.weights @ s.scores[:, r.paper])
                random = np.mean([score(without(rng.choice(others, len(named), replace=False))) for _ in range(2)])
                drops.append((r.score - score(without(named)), r.score - random))
    m = ranking_metrics(np.array(recs), test[users])
    cached = ranking_metrics(np.load(config.PROCESSED / "test_recs" / "hybrid_adaptive.npy")[users], test[users])
    d, n = np.array(drops), len(n_model)
    result = {
        "users": n_users, "engine_ndcg@10": round(float(m["ndcg"].mean()), 4),
        "evaluated_hybrid_ndcg@10_same_users": round(float(cached["ndcg"].mean()), 4),
        "with_at_least_1_model_reason": round(float(np.mean(np.array(n_model) >= 1)), 4),
        "with_at_least_2_model_reasons": round(float(np.mean(np.array(n_model) >= 2)), 4),
        "mean_model_reasons": round(float(np.mean(n_model)), 2),
        "rule_frequency": {k: round(v / n, 3) for k, v in rules.most_common()},
        "fidelity": {"cases": len(d), "mean_drop_named_papers": round(float(d[:, 0].mean()), 3),
                     "mean_drop_random_papers": round(float(d[:, 1].mean()), 3),
                     "named_drop_is_larger": round(float((d[:, 0] > d[:, 1]).mean()), 3),
                     "wilcoxon_p": float(wilcoxon(d[:, 0], d[:, 1], alternative="greater").pvalue)}}
    (config.ROOT / "reports" / "explanations.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
