"""Multi-label classification: predict researchers' tags from the text of unseen papers.

Papers are split 70/10/20. The decision threshold is chosen on the 10%, scores are on the 20%.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, models

GENERIC = {"review", "methods", "method", "software", "analysis", "theory", "thesis", "human", "tool", "data", "book",
           "model", "modeling", "systems", "information", "structure", "biology", "method", "article", "paper", "science",
           "important", "research", "reference", "introduction", "phd", "general", "tutorial", "computational", "design",
           "survey", "complexity", "background", "project", "technology", "development", "function", "computer"}


def main(n_tags=50):
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    tags = sparse.load_npz(config.PROCESSED / "tags.npz")
    names = json.loads((config.PROCESSED / "tag_names.json").read_text(encoding="utf-8"))
    cols = [i for i, n in enumerate(names) if n not in GENERIC][:n_tags]  # names are sorted by frequency
    tagged = np.flatnonzero(np.diff(tags.indptr) > 0)
    y = tags[tagged][:, cols].toarray().astype(int)
    order = np.random.default_rng(config.SEED).permutation(len(tagged))
    a, b = int(0.7 * len(order)), int(0.8 * len(order))
    train, val, test = order[:a], order[a:b], order[b:]
    tfidf = models.tfidf_features(papers)[0][tagged]
    emb = np.load(config.PROCESSED / "emb_minilm.npy")[tagged]
    emb = StandardScaler().fit(emb[train]).transform(emb)
    rows, probs = {}, {}
    for name, x, c in (("tfidf", tfidf, 10.0), ("minilm", emb, 0.01)):
        t = time.time()
        clf = OneVsRestClassifier(LogisticRegression(C=c, class_weight="balanced", max_iter=300), n_jobs=2)
        clf.fit(x[train], y[train])
        probs[name] = clf.predict_proba(x)
        rows[name] = {"seconds": round(time.time() - t, 1)}
    probs["average of both"] = (probs["tfidf"] + probs["minilm"]) / 2
    rows["average of both"] = {}
    grid = np.arange(0.2, 0.96, 0.05)
    for name, p in probs.items():
        cut = max(grid, key=lambda g: f1_score(y[val], p[val] > g, average="micro", zero_division=0))
        rows[name].update(threshold=round(float(cut), 2),
                          micro_f1=round(f1_score(y[test], p[test] > cut, average="micro"), 3),
                          macro_f1=round(f1_score(y[test], p[test] > cut, average="macro"), 3),
                          mean_average_precision=round(average_precision_score(y[test], p[test], average="macro"), 3))
    rows["always the most common tag"] = {
        "micro_f1": round(f1_score(y[test], np.tile(np.eye(len(cols), dtype=int)[y[train].sum(0).argmax()], (len(test), 1)), average="micro"), 3),
        "mean_average_precision": round(float(y[test].mean(0).mean()), 3)}
    best = probs["average of both"][test]
    ap = {names[c]: round(average_precision_score(y[test][:, i], best[:, i]), 3) for i, c in enumerate(cols)}
    ranked = sorted(ap.items(), key=lambda t: -t[1])
    out = {"tags": len(cols), "papers": {"train": len(train), "val": len(val), "test": len(test)}, "models": rows,
           "easiest_tags": ranked[:6], "hardest_tags": ranked[-6:]}
    (config.ROOT / "reports" / "tag_classification.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
